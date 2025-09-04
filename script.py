import base64
import io
import re
import time
import json
import asyncio
import aiohttp
from datetime import date
from pathlib import Path

import gradio as gr
import requests
import torch
from PIL import Image

from modules import shared
from modules.models import load_model, unload_model
from modules.ui import create_refresh_button

torch._C._jit_set_profiling_mode(False)

# Easy Diffusion Generator Extension
# 
# This extension allows you to generate images using Easy Diffusion through the text-generation-webui interface.
# 
# HOW TO USE:
# 1. Make sure Easy Diffusion is running on http://localhost:9000 (or change the address in settings)
# 2. Choose your mode:
#    - Manual: Click "Force the picture response" button to generate images
#    - Immersive/Interactive: Use trigger words like "send me an image" or "message me a picture"
#    - Picturebook/Adventure: Every AI response will generate an image
# 3. Configure your generation parameters in the UI
# 4. Start chatting with your AI character!
#
# TRIGGER WORDS for Interactive mode:
# - "send me an image/picture/photo"
# - "message me a pic/selfie"
# - "mail me a snapshot"
# - Any combination of: send/mail/message + image/pic/picture/photo/snap/selfie/meme

# parameters which can be customized in settings.json of webui
params = {
    'address': 'http://localhost:9000',
    'mode': 1,  # modes of operation: 0 (Manual only), 1 (Immersive/Interactive - looks for words to trigger), 2 (Picturebook Adventure - Always on)
    'manage_VRAM': False,
    'save_img': False,
    'prompt_prefix': '(Masterpiece:1.1), detailed, intricate, colorful',
    'negative_prompt': '(worst quality, low quality:1.3)',
    'width': 1280,
    'height': 960,
    'seed': -1,
    'used_random_seed': True,
    'num_outputs': 1,
    'num_inference_steps': 25,
    'guidance_scale': 7.5,
    'vram_usage_level': 'low',
    'sampler_name': 'deis',
    'use_stable_diffusion_model': 'animagineXL40_v4Opt',
    'clip_skip': False,
    'use_vae_model': '',
    'stream_progress_updates': True,
    'stream_image_progress': False,
    'show_only_filtered_image': True,
    'block_nsfw': False,
    'output_format': 'png',
    'output_quality': 75,
    'output_lossless': False,
    'metadata_output_format': 'none',
    'use_text_encoder_model': '',
    'enable_vae_tiling': True,
    'scheduler_name': 'simple',
    'session_id': str(int(time.time() * 1000)),  # timestamp in milliseconds
    'textgen_prefix': 'Please provide a detailed and vivid description of [subject]',
    'poll_interval': 1.0,  # seconds between polling attempts
    'max_poll_attempts': 300,  # maximum number of polling attempts (5 minutes at 1 second intervals)
    'timeout': 300  # overall timeout in seconds
}

picture_response = False  # specifies if the next model response should appear as a picture


def remove_surrounded_chars(string):
    # this expression matches to 'as few symbols as possible (0 upwards) between any asterisks' OR
    # 'as few symbols as possible (0 upwards) between an asterisk and the end of the string'
    return re.sub('\*[^\*]*?(\*|$)', '', string)


def triggers_are_in(string):
    string = remove_surrounded_chars(string)
    # regex searches for make|send|main|message|me (at the end of the word) followed by
    # a whole word of image|pic|picture|photo|snap|snapshot|selfie|meme(s),
    # (?aims) are regex parser flags
    return bool(re.search('(?aims)(make|send|mail|message|me)\\b.+?\\b(image|pic(ture)?|photo|snap(shot)?|selfie|meme)s?\\b', string))


def state_modifier(state):
    if picture_response:
        state['stream'] = False

    return state


def input_modifier(string):
    """
    This function is applied to your text inputs before
    they are fed into the model.
    """

    global params

    if not params['mode'] == 1:  # if not in immersive/interactive mode, do nothing
        return string

    if triggers_are_in(string):  # if we're in it, check for trigger words
        toggle_generation(True)
        string = string.lower()
        if "of" in string:
            subject = string.split('of', 1)[1]  # subdivide the string once by the first 'of' instance and get what's coming after it
            string = params['textgen_prefix'].replace("[subject]", subject)
        else:
            string = params['textgen_prefix'].replace("[subject]", "your appearance, your surroundings and what you are doing right now")

    print(f"Modified prompt: {string}")
    return string


async def poll_stream_url(session, stream_url, start_time):
    """
    Poll the stream URL until the generation is complete
    """
    poll_count = 0
    
    # Ensure stream_url is a full URL
    print(f"Original stream_url: {stream_url}")
    if stream_url.startswith('/'):
        stream_url = params['address'] + stream_url
    print(f"Full stream_url: {stream_url}")
    
    while True:
        poll_count += 1
        
        # Check for timeout
        if time.time() - start_time > params['timeout']:
            raise Exception('Generation timed out')
        
        # Check for max poll attempts
        if poll_count > params['max_poll_attempts']:
            raise Exception('Maximum polling attempts reached')
        
        try:
            print(f"Polling attempt {poll_count}: GET {stream_url}")
            async with session.get(stream_url) as response:
                print(f"Response status: {response.status}")
                if response.status != 200:
                    response_text = await response.text()
                    print(f"Error response body: {response_text}")
                    raise Exception(f'Stream HTTP error! status: {response.status}, body: {response_text}')
                
                response_text = await response.text()
                print(f"Response text length: {len(response_text)}")
                
                # Skip empty responses
                if not response_text.strip():
                    print("Empty response, continuing...")
                    await asyncio.sleep(params['poll_interval'])
                    continue
                
                # Parse JSON response
                try:
                    data = json.loads(response_text)
                except json.JSONDecodeError:
                    # Handle multiple JSON objects in stream (one per line)
                    lines = response_text.strip().split('\n')
                    if lines:
                        try:
                            data = json.loads(lines[-1])  # Use the last line
                        except json.JSONDecodeError:
                            await asyncio.sleep(params['poll_interval'])
                            continue
                    else:
                        await asyncio.sleep(params['poll_interval'])
                        continue
                
                # Check if generation is complete
                if data.get('status') == 'succeeded':
                    if data.get('output'):
                        # Handle Easy Diffusion format: output is a list with data URLs
                        return data['output']
                    elif data.get('images'):
                        return data['images']
                
                # Check for error status
                if data.get('status') == 'failed':
                    raise Exception(f'Generation failed: {data.get("error", "Unknown error")}')
                
                # Check if there's a step update
                if data.get('step') and data.get('total_steps'):
                    step = data['step']
                    total_steps = data['total_steps']
                    step_time = data.get('step_time', 0)
                    remaining_time = (total_steps - step) * step_time
                    print(f"Generating... Step {step} of {total_steps} completed, {remaining_time:.1f}s left")
                elif data.get('step'):
                    print(f"Generating... Step {data['step']}")
                
                # Continue polling
                await asyncio.sleep(params['poll_interval'])
                
        except Exception as e:
            print(f"Error polling stream: {e}")
            raise


async def get_easy_diffusion_pictures(description, character):
    """
    Get and save the Easy Diffusion-generated picture
    """
    global params

    description = re.sub('<audio.*?</audio>', ' ', description)
    description = f"({description}:1)"

    # Create the request payload for Easy Diffusion API
    payload = {
        "prompt": params['prompt_prefix'] + description,
        "negative_prompt": params['negative_prompt'],
        "width": params['width'],
        "height": params['height'],
        "num_outputs": params['num_outputs'],
        "num_inference_steps": params['num_inference_steps'],
        "guidance_scale": params['guidance_scale'],
        "seed": params['seed'] if params['seed'] != -1 else 1,
        "used_random_seed": params['used_random_seed'],
        "sampler_name": params['sampler_name'],
        "scheduler_name": params['scheduler_name'],
        "use_stable_diffusion_model": params['use_stable_diffusion_model'],
        "use_vae_model": params['use_vae_model'],
        "use_text_encoder_model": params['use_text_encoder_model'],
        "clip_skip": params['clip_skip'],
        "enable_vae_tiling": params['enable_vae_tiling'],
        "vram_usage_level": params['vram_usage_level'],
        "output_format": params['output_format'],
        "output_quality": params['output_quality'],
        "output_lossless": params['output_lossless'],
        "stream_progress_updates": params['stream_progress_updates'],
        "stream_image_progress": params['stream_image_progress'],
        "show_only_filtered_image": params['show_only_filtered_image'],
        "block_nsfw": params['block_nsfw'],
        "metadata_output_format": params['metadata_output_format'],
        "session_id": params['session_id']
    }

    print(f'Prompting the Easy Diffusion image generator via the API on {params["address"]}...')
    
    try:
        async with aiohttp.ClientSession() as session:
            # Send the initial request to Easy Diffusion API
            async with session.post(f'{params["address"]}/render', json=payload) as response:
                if response.status != 200:
                    raise Exception(f'HTTP error! status: {response.status}')
                
                data = await response.json()
                print(f"Initial response keys: {list(data.keys())}")
                
                # Easy Diffusion returns images directly or with a stream URL
                if data.get('images'):
                    # Direct image response
                    print("Received direct images response")
                    output = data['images']
                elif data.get('stream'):
                    # Stream response - poll until completion
                    stream_url = data['stream']
                    print(f"Starting stream polling from: {stream_url}")
                    start_time = time.time()
                    output = await poll_stream_url(session, stream_url, start_time)
                else:
                    print(f"Unexpected response format: {data}")
                    raise Exception('No images or stream URL received from server')
                
    except Exception as e:
        print(f'Error generating image: {e}')
        raise

    visible_result = ""
    
    # Process the output images
    if isinstance(output, list):
        images = output
    else:
        images = [output]
    
    for i, img_data in enumerate(images):
        # Handle Easy Diffusion output format
        if isinstance(img_data, dict) and 'data' in img_data:
            # Easy Diffusion format: {"data": "data:image/png;base64,..."}
            img_str = img_data['data']
        else:
            # Direct string format
            img_str = img_data
        
        if params['save_img']:
            # Save image to file
            if img_str.startswith('data:image/'):
                # Handle data URL format
                img_bytes = base64.b64decode(img_str.split(",", 1)[1])
            else:
                # Handle base64 string
                img_bytes = base64.b64decode(img_str)

            variadic = f'{date.today().strftime("%Y_%m_%d")}/{character}_{int(time.time())}_{i}'
            output_file = Path(f'extensions/easy_diffusion_generator/outputs/{variadic}.png')
            output_file.parent.mkdir(parents=True, exist_ok=True)

            with open(output_file.as_posix(), 'wb') as f:
                f.write(img_bytes)

            visible_result = visible_result + f'<img src="/file/extensions/easy_diffusion_generator/outputs/{variadic}.png" alt="{description}" style="max-width: unset; max-height: unset;">\n'
        else:
            # Display image in chat
            if img_str.startswith('data:image/'):
                # Already in data URL format
                image_data_url = img_str
            else:
                # Convert base64 to data URL
                image = Image.open(io.BytesIO(base64.b64decode(img_str)))
                # lower the resolution of received images for the chat, otherwise the log size gets out of control quickly with all the base64 values in visible history
                image.thumbnail((300, 300))
                buffered = io.BytesIO()
                image.save(buffered, format="PNG")
                buffered.seek(0)
                image_bytes = buffered.getvalue()
                image_data_url = "data:image/png;base64," + base64.b64encode(image_bytes).decode()
            
            visible_result = visible_result + f'<img src="{image_data_url}" alt="{description}">\n'

    return visible_result


def output_modifier(string, state):
    """
    This function is applied to the model outputs.
    """
    print(f"We have an output string: {string}")
    global picture_response, params

    if not picture_response:
        return string

    string = remove_surrounded_chars(string)
    string = string.replace('"', '')
    string = string.replace('"', '')
    string = string.replace('\n', ' ')
    string = string.strip()

    if string == '':
        string = 'no viable description in reply, try regenerating'
        return string

    text = ""
    if (params['mode'] < 2):
        toggle_generation(False)
        text = f'*Sends a picture which portrays: "{string}"*'
    else:
        text = string

    # Run the async function in a new event loop
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        string = loop.run_until_complete(get_easy_diffusion_pictures(string, state['character_menu'])) + "\n" + text
        loop.close()
    except Exception as e:
        string = f"Error generating image: {str(e)}"
        print(f"Error in output_modifier: {e}")

    return string


def bot_prefix_modifier(string):
    """
    This function is only applied in chat mode. It modifies
    the prefix text for the Bot and can be used to bias its
    behavior.
    """

    return string


def toggle_generation(*args):
    global picture_response, shared

    if not args:
        picture_response = not picture_response
    else:
        picture_response = args[0]

    shared.processing_message = "*Is sending a picture...*" if picture_response else "*Is typing...*"


def filter_address(address):
    address = address.strip()
    address = re.sub('\/$', '', address)  # remove trailing /s
    if not address.startswith('http'):
        address = 'http://' + address
    return address


def easy_diffusion_api_address_update(address):
    global params

    msg = "✔️ Easy Diffusion API is found on:"
    address = filter_address(address)
    params.update({"address": address})
    try:
        # Try to connect to Easy Diffusion API
        response = requests.get(url=f'{params["address"]}/api/info', timeout=5)
        response.raise_for_status()
    except:
        try:
            # Fallback: try the render endpoint
            response = requests.get(url=f'{params["address"]}/render', timeout=5)
            if response.status_code in [200, 405]:  # 405 is Method Not Allowed, which means endpoint exists
                pass  # API is available
            else:
                raise Exception("API not available")
        except:
            msg = "❌ No Easy Diffusion API endpoint on:"

    return gr.Textbox.update(label=msg)


def custom_css():
    path_to_css = Path(__file__).parent.resolve() / 'style.css'
    return open(path_to_css, 'r').read()


def get_samplers():
    try:
        response = requests.get(url=f'{params["address"]}/api/samplers', timeout=5)
        response.raise_for_status()
        samplers = [x["name"] for x in response.json()]
    except:
        # Fallback to common samplers if API is not available
        samplers = ['euler', 'euler_a', 'heun', 'dpm_2', 'dpm_2_a', 'lms', 'dpm_fast', 'dpm_adaptive', 'dpmpp_2m', 'dpmpp_2s_a', 'dpmpp_2m_a', 'dpmpp_sde', 'dpmpp_sde_a', 'dpmpp_2m_sde', 'dpmpp_2m_sde_a', 'dpmpp_3m_sde', 'dpmpp_3m_sde_a', 'ddpm', 'ddim', 'deis', 'unipc', 'lcm']

    return samplers


def get_models():
    try:
        response = requests.get(url=f'{params["address"]}/api/models', timeout=5)
        response.raise_for_status()
        models = [x["name"] for x in response.json()]
    except:
        # Fallback to common models if API is not available
        models = ['stable-diffusion-v1-5', 'stable-diffusion-v2-1', 'animagineXL40_v4Opt']

    return models


def get_vae_models():
    try:
        response = requests.get(url=f'{params["address"]}/api/vae-models', timeout=5)
        response.raise_for_status()
        vae_models = [x["name"] for x in response.json()]
    except:
        # Fallback to common VAE models if API is not available
        vae_models = ['', 'vae-ft-mse-840000-ema-pruned', 'vae-ft-ema-560000-ema-pruned']

    return vae_models


def ui():
    # Gradio elements
    with gr.Accordion("Easy Diffusion Generator Parameters", open=True, elem_classes="EDG"):
        with gr.Row():
            address = gr.Textbox(placeholder=params['address'], value=params['address'], label='Easy Diffusion API address')
            modes_list = ["Manual", "Immersive/Interactive", "Picturebook/Adventure"]
            mode = gr.Dropdown(modes_list, value=modes_list[params['mode']], label="Mode of operation", type="index")
            with gr.Column(scale=1, min_width=300):
                manage_VRAM = gr.Checkbox(value=params['manage_VRAM'], label='Manage VRAM')
                save_img = gr.Checkbox(value=params['save_img'], label='Keep original images and use them in chat')

            force_pic = gr.Button("Force the picture response")
            suppr_pic = gr.Button("Suppress the picture response")

        with gr.Accordion("Generation parameters", open=False):
            prompt_prefix = gr.Textbox(placeholder=params['prompt_prefix'], value=params['prompt_prefix'], label='Prompt Prefix (best used to describe the look of the character)')
            textgen_prefix = gr.Textbox(placeholder=params['textgen_prefix'], value=params['textgen_prefix'], label='textgen prefix (type [subject] where the subject should be placed)')
            negative_prompt = gr.Textbox(placeholder=params['negative_prompt'], value=params['negative_prompt'], label='Negative Prompt')
            
            with gr.Row():
                with gr.Column():
                    width = gr.Slider(64, 2048, value=params['width'], step=64, label='Width')
                    height = gr.Slider(64, 2048, value=params['height'], step=64, label='Height')
                with gr.Column():
                    num_outputs = gr.Slider(1, 10, value=params['num_outputs'], step=1, label='Number of outputs')
                    num_inference_steps = gr.Slider(1, 150, value=params['num_inference_steps'], step=1, label="Inference steps")
            
            with gr.Row():
                seed = gr.Number(label="Seed", value=params['seed'], elem_id="seed_box")
                used_random_seed = gr.Checkbox(value=params['used_random_seed'], label='Use random seed')
                guidance_scale = gr.Number(label="Guidance Scale", value=params['guidance_scale'], elem_id="guidance_scale_box")
            
            with gr.Row():
                with gr.Column(variant="compact", elem_id="sampler_col"):
                    with gr.Row(elem_id="sampler_row"):
                        sampler_name = gr.Dropdown(value=params['sampler_name'], allow_custom_value=True, label='Sampler', elem_id="sampler_box")
                        create_refresh_button(sampler_name, lambda: None, lambda: {'choices': get_samplers()}, 'refresh-button')
                    scheduler_name = gr.Dropdown(value=params['scheduler_name'], choices=['simple', 'karras', 'exponential', 'sgm_uniform'], label='Scheduler')
                
                with gr.Column(variant="compact", elem_id="model_col"):
                    with gr.Row(elem_id="model_row"):
                        use_stable_diffusion_model = gr.Dropdown(value=params['use_stable_diffusion_model'], allow_custom_value=True, label='Model', elem_id="model_box")
                        create_refresh_button(use_stable_diffusion_model, lambda: None, lambda: {'choices': get_models()}, 'refresh-button')
                    use_vae_model = gr.Dropdown(value=params['use_vae_model'], allow_custom_value=True, label='VAE Model', elem_id="vae_box")
            
            with gr.Row():
                vram_usage_level = gr.Dropdown(value=params['vram_usage_level'], choices=['low', 'medium', 'high'], label='VRAM Usage Level')
                output_format = gr.Dropdown(value=params['output_format'], choices=['jpeg', 'png', 'webp'], label='Output Format')
                output_quality = gr.Slider(1, 100, value=params['output_quality'], step=1, label='Output Quality')
            
            with gr.Row():
                clip_skip = gr.Checkbox(value=params['clip_skip'], label='Clip Skip')
                enable_vae_tiling = gr.Checkbox(value=params['enable_vae_tiling'], label='Enable VAE Tiling')
                block_nsfw = gr.Checkbox(value=params['block_nsfw'], label='Block NSFW')
                output_lossless = gr.Checkbox(value=params['output_lossless'], label='Lossless Output')
            
            with gr.Row():
                stream_progress_updates = gr.Checkbox(value=params['stream_progress_updates'], label='Stream Progress Updates')
                stream_image_progress = gr.Checkbox(value=params['stream_image_progress'], label='Stream Image Progress')
                show_only_filtered_image = gr.Checkbox(value=params['show_only_filtered_image'], label='Show Only Filtered Image')
            
            with gr.Row():
                poll_interval = gr.Number(label="Poll Interval (seconds)", value=params['poll_interval'], elem_id="poll_interval_box")
                max_poll_attempts = gr.Number(label="Max Poll Attempts", value=params['max_poll_attempts'], elem_id="max_poll_attempts_box")
                timeout = gr.Number(label="Timeout (seconds)", value=params['timeout'], elem_id="timeout_box")

    # Event functions to update the parameters in the backend
    address.change(lambda x: params.update({"address": filter_address(x)}), address, None)
    mode.select(lambda x: params.update({"mode": x}), mode, None)
    mode.select(lambda x: toggle_generation(x > 1), inputs=mode, outputs=None)
    manage_VRAM.change(lambda x: params.update({"manage_VRAM": x}), manage_VRAM, None)
    save_img.change(lambda x: params.update({"save_img": x}), save_img, None)

    address.submit(fn=easy_diffusion_api_address_update, inputs=address, outputs=address)
    prompt_prefix.change(lambda x: params.update({"prompt_prefix": x}), prompt_prefix, None)
    textgen_prefix.change(lambda x: params.update({"textgen_prefix": x}), textgen_prefix, None)
    negative_prompt.change(lambda x: params.update({"negative_prompt": x}), negative_prompt, None)
    width.change(lambda x: params.update({"width": x}), width, None)
    height.change(lambda x: params.update({"height": x}), height, None)
    num_outputs.change(lambda x: params.update({"num_outputs": x}), num_outputs, None)
    num_inference_steps.change(lambda x: params.update({"num_inference_steps": x}), num_inference_steps, None)
    seed.change(lambda x: params.update({"seed": x}), seed, None)
    used_random_seed.change(lambda x: params.update({"used_random_seed": x}), used_random_seed, None)
    guidance_scale.change(lambda x: params.update({"guidance_scale": x}), guidance_scale, None)
    sampler_name.change(lambda x: params.update({"sampler_name": x}), sampler_name, None)
    scheduler_name.change(lambda x: params.update({"scheduler_name": x}), scheduler_name, None)
    use_stable_diffusion_model.change(lambda x: params.update({"use_stable_diffusion_model": x}), use_stable_diffusion_model, None)
    use_vae_model.change(lambda x: params.update({"use_vae_model": x}), use_vae_model, None)
    vram_usage_level.change(lambda x: params.update({"vram_usage_level": x}), vram_usage_level, None)
    output_format.change(lambda x: params.update({"output_format": x}), output_format, None)
    output_quality.change(lambda x: params.update({"output_quality": x}), output_quality, None)
    clip_skip.change(lambda x: params.update({"clip_skip": x}), clip_skip, None)
    enable_vae_tiling.change(lambda x: params.update({"enable_vae_tiling": x}), enable_vae_tiling, None)
    block_nsfw.change(lambda x: params.update({"block_nsfw": x}), block_nsfw, None)
    output_lossless.change(lambda x: params.update({"output_lossless": x}), output_lossless, None)
    stream_progress_updates.change(lambda x: params.update({"stream_progress_updates": x}), stream_progress_updates, None)
    stream_image_progress.change(lambda x: params.update({"stream_image_progress": x}), stream_image_progress, None)
    show_only_filtered_image.change(lambda x: params.update({"show_only_filtered_image": x}), show_only_filtered_image, None)
    
    poll_interval.change(lambda x: params.update({"poll_interval": x}), poll_interval, None)
    max_poll_attempts.change(lambda x: params.update({"max_poll_attempts": x}), max_poll_attempts, None)
    timeout.change(lambda x: params.update({"timeout": x}), timeout, None)

    force_pic.click(lambda x: toggle_generation(True), inputs=force_pic, outputs=None)
    suppr_pic.click(lambda x: toggle_generation(False), inputs=suppr_pic, outputs=None) 