import streamlit as st
import json
from PIL import Image, ImageOps
from io import BytesIO

from ai_engine import (initialize_client, analyze_image, generate_captions, generate_transformations)
from meme_renderer import (render_variations, export_meme, combine_images)

# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(page_title="MemeForge",page_icon="🔥",layout="wide")
st.title("🔥 MemeForge")
st.caption("Your image. Your humor. Your meme.")


# ==============================
# API CONFIGURATION
# ==============================

try:
    client = initialize_client(st.secrets["GROQ_API_KEY"])
except Exception:
    st.error("Groq API configuration is missing.")
    st.stop()


# ==============================
# SESSION STATE
# ==============================

defaults = {
    "reference_image": None,
    "image_analysis": "",
    "variations": [],
    "generated_memes": [],
    "message": "",
    "humor_style": "",
    "generation_mode": "Caption-based",
    "iteration": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==============================
# APPLICATION LAYOUT
# ==============================

left, right = st.columns([1, 2], gap="large")

# ==============================
# USER INPUT
# ==============================

with left:
    st.header("1. Create your meme")
    uploaded_images = st.file_uploader("Upload reference images (up to 3)", 
                                       type=["png", "jpg", "jpeg", "webp"],
                                       accept_multiple_files=True)
    reference_image = None

    if len(uploaded_images) > 3:
        st.warning("Please upload a maximum of 3 images.")
    elif uploaded_images:
        try:
            images = []
            for uploaded_image in uploaded_images:
                image = Image.open(BytesIO(uploaded_image.getvalue()))
                image = ImageOps.exif_transpose(image).convert("RGB")
                images.append(image)

            if len(images) > 1:
                image_layout = st.radio("Image arrangement", ["Horizontal", "Vertical"], horizontal=True)
                reference_image = combine_images(images, image_layout)
            else:
                reference_image = images[0]
            st.image(reference_image, caption="Reference template", width=300)

        except Exception:
            reference_image = None
            st.error("Unable to open the uploaded images.")

    message = st.text_area("What do you want your meme to express?",
                           placeholder="Describe a situation, message or joke...",
                           height=120)

    humor_style = st.selectbox("Humor style", ["Sarcastic", "Relatable", "Absurd", "Wholesome", 
                                                "Dry Humor", "Satirical", "Random"])

    generation_mode = st.selectbox("Generation mode", ["Caption-based", "Image Transformation","Combined"])

    mode_descriptions = {"Caption-based": "Preserve the original image and add AI captions.",
                         "Image Transformation": "Apply AI-directed visual effects without captions.",
                         "Combined": "Combine AI-directed visual effects and captions."}

    st.caption(mode_descriptions[generation_mode])

    generate_button = st.button("🔥 Generate Memes", type="primary", use_container_width=True)


    # Initial meme generation
    if generate_button:
        if reference_image is None:
            st.warning("Please upload a reference image.")
        elif not message.strip():
            st.warning("Please enter an intended message.")
        else:
            try:
                with st.spinner("Analyzing your reference image..."):
                    analysis = analyze_image(client, reference_image)
                with st.spinner("Generating meme variations..."):
                    if generation_mode == "Caption-based":
                        variations = generate_captions(client, analysis, message, humor_style)
                    else:
                        variations = generate_transformations(client, analysis, message, humor_style, generation_mode)
                    memes = render_variations(reference_image, variations, generation_mode)
                
                st.session_state.reference_image = (reference_image.copy())
                st.session_state.image_analysis = analysis
                st.session_state.variations = variations
                st.session_state.generated_memes = memes
                st.session_state.message = message
                st.session_state.humor_style = humor_style
                st.session_state.generation_mode = generation_mode
                st.session_state.iteration = 1
                st.session_state.pop("selected_meme", None)
                st.success("Four memes generated!")
            except Exception as error:
                st.error(f"Generation failed: {error}")


# ==============================
# GENERATED RESULTS
# ==============================

with right:
    st.header("2. Generated memes")
    if not st.session_state.generated_memes:
        st.info("Your generated memes will appear here.")
    else:
        st.caption(f"Generation round: {st.session_state.iteration} | "
                   f"Mode: {st.session_state.generation_mode}")
        st.caption(f"Message: {st.session_state.message} | "
                   f"Style: {st.session_state.humor_style}")
        memes = st.session_state.generated_memes
        gallery = st.columns(2)

        for i, meme in enumerate(memes):
            with gallery[i % 2]:
                st.image(meme, caption=f"Variation {i + 1}", use_container_width=True)
                st.download_button(
                    label=f"Download Variation {i + 1}",
                    data=export_meme(meme),
                    file_name=f"MemeForge_{i + 1}.png",
                    mime="image/png",
                    key=f"download_{i}",
                    use_container_width=True
                )


        # ==============================
        # INTERACTIVE REFINEMENT
        # ==============================

        st.divider()
        st.header("3. Refine your meme")
        selected_index = st.radio(
            "Choose your favorite variation",
            options=list(range(len(memes))),
            format_func=lambda i: f"Variation {i + 1}",
            horizontal=True,
            key="selected_meme"
        )

        feedback = st.text_area(
            "What would you like to change?",
            placeholder=(
                "Make it more sarcastic, shorter, "
                "more absurd, or change the joke..."
            ),
            key="feedback"
        )
        refine_col, download_col = st.columns(2)

        with refine_col:
            refine_button = st.button(
                "✨ Refine Selected Meme",
                type="primary",
                use_container_width=True
            )

        with download_col:
            st.download_button(
                label="Download Selected Meme",
                data=export_meme(memes[selected_index]),
                file_name="MemeForge_Final.png",
                mime="image/png",
                use_container_width=True
            )


        # Refine selected meme
        if refine_button:
            if not feedback.strip():
                st.warning("Please provide some feedback.")
            else:
                try:
                    selected = st.session_state.variations[selected_index]
                    previous_caption = (f"Top: {selected['top_text']}\n"
                                        f"Bottom: {selected['bottom_text']}")
                    
                    with st.spinner("Refining your meme..."):
                        active_mode = st.session_state.generation_mode
                        if active_mode == "Caption-based":
                            revised_variations = generate_captions(
                                client=client,
                                image_analysis=(st.session_state.image_analysis),
                                message=st.session_state.message,
                                humor_style=st.session_state.humor_style,
                                previous_caption=previous_caption,
                                feedback=feedback
                            )
                        else:
                            revised_variations = generate_transformations(
                                client=client,
                                image_analysis=(st.session_state.image_analysis),
                                message=st.session_state.message,
                                humor_style=st.session_state.humor_style,
                                mode=active_mode,
                                previous_variation=json.dumps(selected),
                                feedback=feedback
                            )

                        revised_memes = render_variations(
                            st.session_state.reference_image,
                            revised_variations,
                            active_mode
                        )

                    st.session_state.variations = revised_variations
                    st.session_state.generated_memes = revised_memes
                    st.session_state.iteration += 1
                    st.rerun()

                except Exception as error:
                    st.error(f"Refinement failed: {error}")


        # Show AI image analysis
        with st.expander("View AI image analysis"):
            st.write(st.session_state.image_analysis)


# ==============================
# FOOTER
# ==============================

st.divider()
st.caption("MemeForge | Generative AI Final Project | "
           "Powered by Groq, Qwen, GPT-OSS and Pillow")