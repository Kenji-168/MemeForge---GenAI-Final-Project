import hashlib
import json
import time
import logging
from copy import deepcopy
from io import BytesIO

import streamlit as st
from groq import RateLimitError
from PIL import Image, ImageOps
from ai_engine import initialize_client, analyze_image, generate_captions, generate_transformations
from meme_renderer import combine_images, render_variations, export_meme

st.set_page_config(page_title='MemeForge', page_icon='🔥', layout='wide')
st.title('🔥 MemeForge')
st.caption('AI CREATIVE STUDIO · Your image. Your humor. Your meme.')
try:
    client = initialize_client(st.secrets['GROQ_API_KEY'])
except Exception:
    st.error('Groq API key is missing or invalidly configured. Contact the app owner.')
    st.stop()

state = st.session_state
for key, value in {'rounds': [], 'analysis_cache': {}, 'last_request': 0.0, 'revision': 0, 'history_cursor': 0}.items():
    if key not in state:
        state[key] = value


def preview(image, size=(480, 320)):
    return ImageOps.pad(image.copy().convert('RGB'), size, color='#171923')


def request_ready():
    remaining = 12 - (time.monotonic() - state.last_request)
    if state.last_request and remaining > 0:
        st.warning(f'Please wait {int(remaining) + 1} seconds before another AI request.')
        return False
    state.last_request = time.monotonic()
    return True


def show_error(error):
    if isinstance(error, RateLimitError):
        retry = error.response.headers.get('retry-after')
        st.warning('Groq usage limit reached. ' + (f'Try again in {retry} seconds.' if retry and retry.isdigit() else 'Check the account quota and try again later.'))
    else:
        logging.error('MemeForge operation failed: %s', type(error).__name__)
        st.error('Generation failed. Check your connection, model access, or image and try again.')


def new_variations(record, previous=None, feedback=''):
    if record['mode'] == 'Caption-based':
        caption = json.dumps(previous, ensure_ascii=False) if previous else ''
        return generate_captions(client, record['analysis'], record['message'], record['style'], caption, feedback, panel_count=len(record.get('panels', [])))
    return generate_transformations(client, record['analysis'], record['message'], record['style'], record['mode'], json.dumps(previous) if previous else '', feedback, panel_count=len(record.get('panels', [])))


def render_record(record, variations=None):
    return render_variations(record['image'], record['variations'] if variations is None else variations, record['mode'], panels=record.get('panels'), layout=record.get('arrangement', 'Horizontal'))


def append_round(record):
    state.rounds = (state.rounds[:state.history_cursor + 1] + [record])[-5:]
    state.history_cursor = len(state.rounds) - 1
    state.revision += 1


left, right = st.columns([1, 2], gap='large')
with left:
    st.subheader('01 / Create')
    uploads = st.file_uploader('Reference images (up to 3)', type=['png','jpg','jpeg','webp'], accept_multiple_files=True)
    reference = None
    layout = 'Horizontal'
    images = []
    if len(uploads) > 3:
        st.warning('Choose at most three images.')
    elif uploads:
        try:
            if len(uploads) > 1:
                layout = st.radio('Arrangement', ['Horizontal','Vertical'], horizontal=True)
            images = []
            for upload in uploads:
                if upload.size > 10 * 1024 * 1024:
                    raise ValueError('File too large')
                with Image.open(BytesIO(upload.getvalue())) as source:
                    if source.width * source.height > 25_000_000:
                        raise ValueError('Image too large')
                    image = ImageOps.exif_transpose(source).convert('RGB')
                    image.thumbnail((1600,1600))
                    images.append(image)
            reference = combine_images(images, layout)
            reference.thumbnail((1600,1600))
            st.image(preview(reference), caption='Reference template', width=300)
        except Exception:
            st.warning('Use valid images under 10 MB and 25 megapixels each.')
    message = st.text_area('Your idea', placeholder='Describe a situation or joke...', max_chars=1000)
    style = st.selectbox('Humor style', ['Sarcastic','Relatable','Absurd','Wholesome','Dry Humor','Satirical','Random'])
    mode = st.selectbox('Generation mode', ['Caption-based','Image Transformation','Combined'])
    caption_layout = 'Classic top/bottom'
    if len(images) > 1 and mode != 'Image Transformation':
        caption_layout = st.radio('Caption arrangement', ['Classic top/bottom', 'Per-panel dialogue'], horizontal=True)
        if caption_layout == 'Per-panel dialogue':
            st.caption('One AI caption per image, in upload order. Combined effects are applied to each panel separately.')
    st.caption({'Caption-based':'Original image + AI captions.', 'Image Transformation':'AI-directed filters and distortion, not generative image editing.', 'Combined':'Visual effects + AI captions.'}[mode])
    st.caption('Reference images and prompts are sent to Groq for AI processing. Avoid uploading sensitive information.')
    if st.button('🔥 Generate memes', type='primary', use_container_width=True):
        if reference is None or not message.strip():
            st.warning('Upload valid images and enter an idea.')
        elif request_ready():
            try:
                with st.spinner('Creating four variations...'):
                    digest = hashlib.sha256(export_meme(reference)).hexdigest()
                    if digest not in state.analysis_cache:
                        analysis = analyze_image(client, reference)
                        if not analysis:
                            raise ValueError('Empty analysis')
                        if len(state.analysis_cache) >= 5:
                            state.analysis_cache.pop(next(iter(state.analysis_cache)))
                        state.analysis_cache[digest] = analysis
                    record = dict(image=reference.copy(), analysis=state.analysis_cache[digest], message=message.strip(), style=style, mode=mode, number=1, arrangement=layout, caption_layout=caption_layout, reference_sha256=digest, panels=[im.copy() for im in images] if caption_layout == 'Per-panel dialogue' else [])
                    record['variations'] = new_variations(record)
                    render_record(record)
                    state.rounds = []
                    append_round(record)
            except Exception as error:
                show_error(error)

with right:
    st.subheader('02 / Your creations')
    if not state.rounds:
        st.info('Upload a reference and generate your first four memes.')
    else:
        version = state.revision
        def choose_history():
            state.history_cursor = state[f'history_{version}']
            state.revision += 1

        index = st.selectbox('Generation history (latest five rounds)', list(range(len(state.rounds))), index=state.history_cursor, format_func=lambda i: f"Round {state.rounds[i]['number']}", key=f'history_{version}', on_change=choose_history)
        undo_col, redo_col = st.columns(2)
        with undo_col:
            if st.button('← Undo', disabled=index == 0, use_container_width=True):
                state.history_cursor = index - 1
                state.revision += 1
                st.rerun()
        with redo_col:
            if st.button('Redo →', disabled=index == len(state.rounds) - 1, use_container_width=True):
                state.history_cursor = index + 1
                state.revision += 1
                st.rerun()
        record = state.rounds[index]
        st.caption(f"{record['mode']} · {record['style']} · Round {record['number']} | {index+1}/{len(state.rounds)} saved rounds")
        st.write(record['message'])
        if index < len(state.rounds) - 1:
            st.caption('Refining this earlier round will replace its later rounds.')
        memes = render_record(record)
        selected = st.radio('Select a variation', list(range(4)), format_func=lambda i: f'Variation {i+1}', horizontal=True, key=f'selected_{version}_{index}')
        gallery = st.columns(2)
        for i, meme in enumerate(memes):
            with gallery[i % 2]:
                st.image(preview(meme), caption=f'Variation {i+1}' + (' · Selected' if i == selected else ''), use_container_width=True)
                st.download_button(f'Download {i+1}', export_meme(meme), f'MemeForge_{i+1}.png', 'image/png', key=f'download_{i}', use_container_width=True)
        st.subheader('03 / Refine')
        feedback = st.text_area('What would you change?', max_chars=1000, key=f'feedback_{version}_{index}')
        if st.button('✨ Refine selected', type='primary', use_container_width=True):
            if not feedback.strip():
                st.warning('Enter feedback first.')
            elif request_ready():
                try:
                    with st.spinner('Refining your selection...'):
                        revised = dict(record)
                        revised['variations'] = new_variations(record, record['variations'][selected], feedback.strip())
                        revised['number'] = record['number'] + 1
                        render_record(revised)
                        append_round(revised)
                    st.rerun()
                except Exception as error:
                    show_error(error)
        final = memes[selected]
        final_settings = record['variations'][selected]
        if record['mode'] != 'Image Transformation':
            with st.expander('Edit captions manually (no AI request)'):
                variant = deepcopy(record['variations'][selected])
                if record.get('panels'):
                    variant['panel_texts'] = [st.text_input(f'Panel {i+1} caption', text, max_chars=140, key=f'panel_{version}_{index}_{selected}_{i}') for i, text in enumerate(variant['panel_texts'])]
                else:
                    variant['top_text'] = st.text_input('Top caption', variant['top_text'], max_chars=140, key=f'top_{version}_{index}_{selected}')
                    variant['bottom_text'] = st.text_input('Bottom caption', variant['bottom_text'], max_chars=140, key=f'bottom_{version}_{index}_{selected}')
                    if st.checkbox('Swap top and bottom captions', key=f'swap_{version}_{index}_{selected}'):
                        variant['top_text'], variant['bottom_text'] = variant['bottom_text'], variant['top_text']
                variant['caption_scale'] = st.slider('Caption size', 0.65, 1.35, 1.0, 0.05, key=f'size_{version}_{index}_{selected}')
                try:
                    final = render_record(record, [variant])[0]
                    final_settings = variant
                    st.image(preview(final), width=300)
                except ValueError:
                    st.warning('Caption too long; shorten it. Download uses the original variation.')
        st.download_button('Download final PNG', export_meme(final), 'MemeForge_Final.png', 'image/png', use_container_width=True)
        with st.expander('AI image analysis'):
            st.write(record['analysis'])
st.divider()
st.caption('MemeForge · Generative AI Final Project · Qwen, GPT-OSS, Groq and Pillow')
