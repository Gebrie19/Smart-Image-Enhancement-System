import streamlit as st
import numpy as np
import io
import json
import base64
from datetime import datetime
import time
import matplotlib.pyplot as plt

from PIL import Image

try:
    from streamlit_local_storage import LocalStorage
    local_storage = LocalStorage()
    LOCAL_STORAGE_AVAILABLE = True
except ImportError:
    local_storage = None
    LOCAL_STORAGE_AVAILABLE = False

from modules.image_processing import (
    convert_to_grayscale,
    image_negative,
    adjust_brightness,
    adjust_contrast,
    gamma_correction
)

from modules.histogram import (
    calculate_histogram,
    create_histogram_plot,
    histogram_equalization
)

from modules.filtering import (
    mean_filter,
    median_filter
)

from modules.edge_detection import (
    sobel_edge_detection,
    prewitt_edge_detection,
    canny_edge_detection
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ImageLab | Smart Image Processing",
    page_icon="🖼️",
    layout="wide"
)


# ==========================================
# 1A. BROWSER-BASED RECENT ACTIVITY
# ==========================================

ACTIVITY_STORAGE_KEY = "imagelab_recent_activity_v1"
ACTIVITY_LIMIT = 12


def load_recent_activity():
    """Load this browser's activity history from local storage."""
    if not LOCAL_STORAGE_AVAILABLE:
        return []

    try:
        saved_activity = local_storage.getItem(
            ACTIVITY_STORAGE_KEY,
            key="imagelab_activity_reader"
        )
        if saved_activity is None:
            saved_activity = st.session_state.get("imagelab_activity_reader")
        if saved_activity is None or saved_activity == "":
            return st.session_state.get("_recent_activity_cache", [])
        if isinstance(saved_activity, str):
            saved_activity = json.loads(saved_activity)
        if isinstance(saved_activity, list):
            cleaned_activity = [
                item for item in saved_activity if isinstance(item, dict)
            ][:ACTIVITY_LIMIT]
            st.session_state["_recent_activity_cache"] = cleaned_activity
            return cleaned_activity
        return st.session_state.get("_recent_activity_cache", [])
    except Exception as error:
        st.session_state["_activity_read_error"] = str(error)
        return st.session_state.get("_recent_activity_cache", [])


def save_recent_activity(activity_items):
    """Save recent entries, including the source image needed to reopen them."""
    if not LOCAL_STORAGE_AVAILABLE:
        return False
    try:
        activity_items = activity_items[:ACTIVITY_LIMIT]
        local_storage.setItem(
            ACTIVITY_STORAGE_KEY,
            json.dumps(activity_items, ensure_ascii=False)
        )
        st.session_state["_recent_activity_cache"] = activity_items
        return True
    except Exception as error:
        st.session_state["_activity_save_error"] = str(error)
        return False


def describe_processing_actions(settings):
    """Create a short description of the active processing operations."""
    actions = []
    if settings["brightness"] != 0:
        actions.append(f"Brightness {settings['brightness']:+d}")
    if settings["contrast"] != 1.0:
        actions.append(f"Contrast {settings['contrast']:.1f}")
    if settings["gamma"] != 1.0:
        actions.append(f"Gamma {settings['gamma']:.1f}")
    if settings["equalization"]:
        actions.append("Histogram equalization")
    if settings["filter_method"] != "None":
        actions.append(
            f"{settings['filter_method']} ({settings['kernel_size']}×{settings['kernel_size']})"
        )
    if settings["grayscale"]:
        actions.append("Grayscale")
    if settings["negative"]:
        actions.append("Image negative")
    if settings["edge_method"] != "None":
        actions.append(f"{settings['edge_method']} edge detection")
    if not actions:
        actions.append("Original image / no adjustments")
    return ", ".join(actions)


# Show saved activity and let the visitor reopen an earlier editing session.
st.sidebar.markdown("## 🕘 Recent Activity")
st.sidebar.caption("Saved privately in this browser. Select Open to restore an item.")

if LOCAL_STORAGE_AVAILABLE:
    recent_activity = load_recent_activity()

    if recent_activity:
        for activity_index, activity in enumerate(recent_activity[:ACTIVITY_LIMIT]):
            st.sidebar.markdown(f"**{activity.get('filename', 'Image')}**")
            st.sidebar.caption(
                f"{activity.get('time', '')} · {activity.get('actions', '')}"
            )
            if activity.get("image_data") and activity.get("settings"):
                if st.sidebar.button(
                    "↗ Open",
                    key=f"open_recent_activity_{activity_index}",
                    use_container_width=True
                ):
                    try:
                        image_bytes = base64.b64decode(activity["image_data"])
                        st.session_state["_opened_recent_image_bytes"] = image_bytes
                        st.session_state["_opened_recent_filename"] = activity.get(
                            "filename", "recent_image.jpg"
                        )
                        st.session_state["_opened_recent_mime"] = activity.get(
                            "mime_type", "image/jpeg"
                        )
                        st.session_state["_force_recent_open"] = True
                        st.session_state["_recent_open_pending"] = True
                        for setting_name, setting_value in activity["settings"].items():
                            st.session_state[setting_name] = setting_value
                        st.rerun()
                    except Exception as error:
                        st.sidebar.error(f"Could not open this item: {error}")
            else:
                st.sidebar.caption("This older entry has no saved image. Upload it again to reopen.")
            st.sidebar.markdown("---")
    else:
        st.sidebar.caption("Your saved image-processing sessions will appear here.")

    if st.sidebar.button(
        "🗑️ Clear Activity History",
        use_container_width=True,
        key="clear_activity_history"
    ):
        if save_recent_activity([]):
            st.session_state["_recent_activity_cache"] = []
            st.session_state.pop("_opened_recent_image_bytes", None)
            st.session_state.pop("_opened_recent_filename", None)
            st.session_state["_force_recent_open"] = False
            st.sidebar.success("Activity history cleared.")
            time.sleep(1.5)
            st.rerun()
        else:
            st.sidebar.error("Unable to clear activity history. Please try again.")
else:
    st.sidebar.warning(
        "Activity history needs the streamlit-local-storage package. "
        "Add it to requirements.txt and redeploy."
    )

st.sidebar.markdown("---")



# ==========================================
# 2. PROFESSIONAL WEBSITE STYLING
# ==========================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background: #f4f7fc;
    color: #17243b;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Main headings */

h1, h2, h3 {
    color: #17243b;
    font-weight: 750;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #111c32;
}

[data-testid="stSidebar"] * {
    color: #edf3ff;
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    color: #dbe6ff;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(135deg, #4169e1, #7257ee);
    color: white !important;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    padding: 0.65rem 1rem;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #3156c5, #5940d0);
    color: white !important;
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(65, 105, 225, 0.25);
}

/* FILE UPLOADER AREA */

[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 2px dashed #8ba5e5;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 5px 20px rgba(35, 65, 120, 0.06);
}

/* Upload dropzone */

[data-testid="stFileUploaderDropzone"] {
    background: #edf3ff !important;
    border: 1px dashed #809be0 !important;
    border-radius: 14px !important;
}

/* Upload button */

[data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, #4169e1, #7257ee) !important;
    color: white !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
    padding: 8px 18px !important;
}

[data-testid="stFileUploader"] button:hover {
    background: #3156c5 !important;
    color: white !important;
}

/* Upload text */

[data-testid="stFileUploaderDropzone"] * {
    color: #263b67;
}

/* Download button */

.stDownloadButton > button {
    background: linear-gradient(135deg, #142b50, #3159a8);
    color: white !important;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    min-height: 48px;
}

.stDownloadButton > button:hover {
    background: #244780;
    color: white !important;
}

/* Metrics */

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5eaf3;
    border-radius: 13px;
    padding: 15px;
}

/* Images */

[data-testid="stImage"] img {
    border-radius: 13px;
}

/* Hero banner */

.hero {
    background: linear-gradient(120deg, #101d38, #244d91, #7057ee);
    padding: 48px 42px;
    border-radius: 22px;
    color: white;
    margin-top: 18px;
    margin-bottom: 30px;
    box-shadow: 0 12px 30px rgba(28, 56, 110, 0.18);
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3);
    padding: 8px 15px;
    border-radius: 30px;
    color: white;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.3px;
    margin-bottom: 18px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    line-height: 1.2;
    margin-bottom: 16px;
}

.hero p {
    color: #e4eaff;
    font-size: 16px;
    line-height: 1.8;
    max-width: 760px;
}

/* Feature cards */

.feature-card {
    background: white;
    padding: 23px;
    border-radius: 16px;
    border: 1px solid #e4eaf4;
    min-height: 185px;
    box-shadow: 0 4px 15px rgba(20, 43, 80, 0.04);
    transition: all 0.2s ease;
}

.feature-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 10px 25px rgba(20, 43, 80, 0.10);
}

.feature-icon {
    font-size: 32px;
    margin-bottom: 13px;
}

.feature-card h3 {
    color: #17243b;
    font-size: 18px;
    margin-bottom: 9px;
}

.feature-card p {
    color: #68758c;
    font-size: 14px;
    line-height: 1.6;
}

/* Section heading */

.section-heading {
    font-size: 25px;
    font-weight: 750;
    color: #17243b;
    margin-top: 28px;
    margin-bottom: 8px;
}

.section-description {
    color: #68758c;
    font-size: 15px;
    margin-bottom: 22px;
}

/* Footer */

.footer {
    text-align: center;
    padding: 28px 10px;
    color: #77849a;
    font-size: 13px;
    line-height: 1.8;
}

/* Responsive layout */

@media (max-width: 768px) {
    .hero {
        padding: 30px 22px;
    }

    .hero h1 {
        font-size: 29px;
    }

    .hero p {
        font-size: 14px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. WEBSITE HEADER
# ==========================================

header1, header2 = st.columns([3, 1])

with header1:
    st.markdown(
        '<p style="color:#526ca7;font-weight:800;'
        'letter-spacing:2px;font-size:12px;">'
        'GROUP 5 | COMPUTER VISION PROJECT</p>',
        unsafe_allow_html=True
    )

with header2:
    st.markdown(
        '<p style="text-align:right;color:#4169e1;'
        'font-weight:800;font-size:19px;">IMAGELAB</p>',
        unsafe_allow_html=True
    )


# ==========================================
# 4. HERO SECTION
# ==========================================

# st.html renders HTML directly instead of displaying
# the HTML tags as ordinary text.

st.html("""
<div class="hero">

    <div class="hero-tag">
        SMART IMAGE PROCESSING WORKSPACE
    </div>

    <h1>
        Transform Images.<br>
        Discover Every Detail.
    </h1>

    <p>
        Explore powerful image enhancement and analysis
        techniques in one place. Adjust brightness,
        improve contrast, reduce noise, study histograms,
        and detect image edges using classical
        image-processing algorithms.
    </p>

</div>
""")


# ==========================================
# 5. FEATURE SECTION
# ==========================================

st.markdown(
    '<div class="section-heading">Explore Our Features</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Powerful tools to enhance, process, and understand images.'
    '</div>',
    unsafe_allow_html=True
)

feature1, feature2, feature3, feature4 = st.columns(4)

features = [
    (
        feature1,
        "☀️",
        "Image Enhancement",
        "Control brightness, contrast, gamma, grayscale, and image negative."
    ),
    (
        feature2,
        "📊",
        "Histogram Analysis",
        "Understand pixel intensity distributions and improve contrast."
    ),
    (
        feature3,
        "🔍",
        "Spatial Filtering",
        "Reduce noise and smooth images using mean and median filters."
    ),
    (
        feature4,
        "📐",
        "Edge Detection",
        "Discover image boundaries using Sobel, Prewitt, and Canny."
    )
]

for column, icon, title, description in features:

    with column:

        st.html(f"""
        <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <h3>{title}</h3>
            <p>{description}</p>
        </div>
        """)


# ==========================================
# 6. IMAGE UPLOAD SECTION
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-heading">Start Your Image Journey</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Choose an image from your computer and start exploring.'
    '</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload your image here",
    type=["jpg", "jpeg", "png"],
    help="Supported image formats: JPG, JPEG, PNG."
)

# If a visitor selected Open in Recent Activity, use that saved image until
# another image is uploaded. The uploaded file remains the normal priority.
if st.session_state.pop("_recent_open_pending", False):
    # The Open button was just clicked. Do not let the old uploader value
    # override the selected recent image during this rerun.
    st.session_state["_force_recent_open"] = True
elif uploaded_file is not None:
    if uploaded_file.name != st.session_state.get("_opened_recent_filename"):
        st.session_state["_force_recent_open"] = False

if st.session_state.get("_force_recent_open") and st.session_state.get("_opened_recent_image_bytes"):
    restored_file = io.BytesIO(st.session_state["_opened_recent_image_bytes"])
    restored_file.name = st.session_state.get("_opened_recent_filename", "recent_image.jpg")
    restored_file.type = st.session_state.get("_opened_recent_mime", "image/jpeg")
    uploaded_file = restored_file

st.markdown(
    """
    <p style="text-align:center;color:#71809a;font-size:13px;">
        JPG · JPEG · PNG &nbsp; | &nbsp;
        Select an image to open the processing workspace.
    </p>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 7. LANDING PAGE BEFORE UPLOAD
# ==========================================

if uploaded_file is None:

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">How It Works</div>',
        unsafe_allow_html=True
    )

    step1, step2, step3 = st.columns(3)

    with step1:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">📤</div>
            <h3>01. Upload</h3>
            <p>
                Select an image from your computer
                using the upload area above.
            </p>
        </div>
        """)

    with step2:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">⚙️</div>
            <h3>02. Process</h3>
            <p>
                Apply image enhancement, filtering,
                histogram, and edge detection methods.
            </p>
        </div>
        """)

    with step3:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">📥</div>
            <h3>03. Download</h3>
            <p>
                Compare your results and download
                the processed image.
            </p>
        </div>
        """)

# ==========================================
# 8. IMAGE PROCESSING WORKSPACE
# ==========================================

else:

    try:

        uploaded_file.seek(0)
        original_image = Image.open(uploaded_file)
        original_image.load()

        rgb_image = original_image.convert("RGB")
        image_array = np.array(rgb_image)

        height, width = image_array.shape[:2]

        st.markdown("---")

        st.markdown(
            '<div class="section-heading">Your Editing Workspace</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">'
            'Use the sidebar controls to enhance and analyze your image.'
            '</div>',
            unsafe_allow_html=True
        )


        # ==========================================
        # 9. SIDEBAR CONTROLS
        # ==========================================

        st.sidebar.title("🎨 ImageLab Studio")

        st.sidebar.caption(
            "Your image enhancement and analysis controls."
        )

        if st.sidebar.button(
            "↺ Reset All Adjustments",
            use_container_width=True
        ):

            defaults = {
                "brightness": 0,
                "contrast": 1.0,
                "gamma": 1.0,
                "grayscale": False,
                "negative": False,
                "equalization": False,
                "filter_method": "None",
                "kernel_size": 3,
                "edge_method": "None",
                "edge_source": "Original Image",
                "canny_low": 30,
                "canny_high": 100
            }

            for key, value in defaults.items():
                st.session_state[key] = value


        # Brightness

        st.sidebar.markdown("---")
        st.sidebar.subheader("☀️ Brightness")

        brightness_value = st.sidebar.slider(
            "Brightness Level",
            -100,
            100,
            0,
            key="brightness"
        )


        # Contrast

        st.sidebar.subheader("◐ Contrast")

        contrast_value = st.sidebar.slider(
            "Contrast Level",
            0.1,
            3.0,
            1.0,
            step=0.1,
            key="contrast"
        )


        # Gamma

        st.sidebar.subheader("Gamma Correction")

        gamma_value = st.sidebar.slider(
            "Gamma Level",
            0.1,
            3.0,
            1.0,
            step=0.1,
            key="gamma"
        )


        # Histogram

        st.sidebar.markdown("---")
        st.sidebar.subheader("📊 Histogram")

        equalization_enabled = st.sidebar.checkbox(
            "Apply Histogram Equalization",
            key="equalization"
        )


        # Filtering

        st.sidebar.markdown("---")
        st.sidebar.subheader("🔍 Spatial Filtering")

        filter_method = st.sidebar.selectbox(
            "Filtering Method",
            ["None", "Mean Filter", "Median Filter"],
            key="filter_method"
        )

        kernel_size = st.sidebar.select_slider(
            "Kernel Size",
            options=[3, 5, 7],
            value=3,
            key="kernel_size"
        )


        # Grayscale and negative

        st.sidebar.markdown("---")
        st.sidebar.subheader("Image Transformations")

        grayscale_enabled = st.sidebar.checkbox(
            "Convert to Grayscale",
            key="grayscale"
        )

        negative_enabled = st.sidebar.checkbox(
            "Apply Image Negative",
            key="negative"
        )


        # Edge detection

        st.sidebar.markdown("---")
        st.sidebar.subheader("📐 Edge Detection")

        edge_method = st.sidebar.selectbox(
            "Detection Algorithm",
            ["None", "Sobel", "Prewitt", "Canny"],
            key="edge_method"
        )

        edge_source = st.sidebar.selectbox(
            "Input Image",
            ["Original Image", "Enhanced Image"],
            key="edge_source"
        )

        canny_low = 30
        canny_high = 100

        if edge_method == "Canny":

            st.sidebar.caption("Canny threshold settings")

            canny_low = st.sidebar.slider(
                "Low Threshold",
                0,
                254,
                30,
                key="canny_low"
            )

            canny_high = st.sidebar.slider(
                "High Threshold",
                1,
                255,
                100,
                key="canny_high"
            )


        # ==========================================
        # 10. SAVE RECENT ACTIVITY
        # ==========================================

        activity_settings = {
            "brightness": brightness_value,
            "contrast": contrast_value,
            "gamma": gamma_value,
            "equalization": equalization_enabled,
            "filter_method": filter_method,
            "kernel_size": kernel_size,
            "grayscale": grayscale_enabled,
            "negative": negative_enabled,
            "edge_method": edge_method,
            "edge_source": edge_source,
            "canny_low": canny_low,
            "canny_high": canny_high
        }

        if st.sidebar.button(
            "➕ Add Current Editing to Recent",
            use_container_width=True,
            key="add_current_to_recent"
        ):
            try:
                image_bytes = uploaded_file.getvalue()
                image_data = base64.b64encode(image_bytes).decode("ascii")
                history = load_recent_activity()
                new_activity = {
                    "filename": uploaded_file.name,
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "actions": describe_processing_actions(activity_settings),
                    "settings": activity_settings,
                    "mime_type": getattr(uploaded_file, "type", "image/jpeg"),
                    "image_data": image_data
                }
                history.insert(0, new_activity)
                history = history[:ACTIVITY_LIMIT]

                if save_recent_activity(history):
                    st.sidebar.success("Editing session added to Recent Activity.")
                    time.sleep(1.5)
                    st.rerun()
                else:
                    st.sidebar.error(
                        "The browser could not save this image. The image may be "
                        "too large for browser storage. Try a smaller image."
                    )
            except Exception as error:
                st.sidebar.error(f"Could not add this session: {error}")

        # 11. IMAGE PROCESSING PIPELINE
        # ==========================================

        processed_image = image_array.copy()

        processed_image = adjust_brightness(
            processed_image,
            brightness_value
        )

        processed_image = adjust_contrast(
            processed_image,
            contrast_value
        )

        processed_image = gamma_correction(
            processed_image,
            gamma_value
        )

        if equalization_enabled:

            processed_image = histogram_equalization(
                processed_image
            )


        # ==========================================
        # 12. SPATIAL FILTERING
        # ==========================================

        before_filter = processed_image.copy()

        if filter_method == "Mean Filter":

            processed_image = mean_filter(
                processed_image,
                kernel_size
            )

        elif filter_method == "Median Filter":

            processed_image = median_filter(
                processed_image,
                kernel_size
            )

        after_filter = processed_image.copy()

        filter_difference = 0.0
        difference_image = None

        if filter_method != "None":

            filter_difference = float(
                np.mean(
                    np.abs(
                        before_filter.astype(np.float32) -
                        after_filter.astype(np.float32)
                    )
                )
            )

            raw_difference = np.abs(
                before_filter.astype(np.int16) -
                after_filter.astype(np.int16)
            )

            difference_image = np.clip(
                raw_difference.astype(np.float32) * 4,
                0,
                255
            ).astype(np.uint8)


        # ==========================================
        # 13. GRAYSCALE AND NEGATIVE
        # ==========================================

        if grayscale_enabled:

            processed_image = convert_to_grayscale(
                processed_image
            )

        if negative_enabled:

            processed_image = image_negative(
                processed_image
            )


        # ==========================================
        # 14. IMAGE INFORMATION
        # ==========================================

        info1, info2, info3 = st.columns(3)

        info1.metric("Image Width", f"{width} px")
        info2.metric("Image Height", f"{height} px")
        info3.metric("Total Pixels", f"{width * height:,}")


        # ==========================================
        # 15. IMAGE COMPARISON
        # ==========================================

        st.markdown("### 🖼️ Image Comparison")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**Original Image**")

            st.image(
                rgb_image,
                use_container_width=True
            )

        with col2:

            st.markdown("**Enhanced Image**")

            st.image(
                processed_image,
                use_container_width=True
            )


        # ==========================================
        # 16. FILTERING ANALYSIS
        # ==========================================

        if filter_method != "None":

            st.markdown("---")
            st.subheader("🔍 Filtering Analysis")

            st.info(
                f"Method: {filter_method} | "
                f"Kernel: {kernel_size} × {kernel_size}"
            )

            filter_col1, filter_col2 = st.columns(2)

            with filter_col1:

                st.markdown("**Before Filtering**")

                st.image(
                    before_filter,
                    use_container_width=True
                )

            with filter_col2:

                st.markdown("**After Filtering**")

                st.image(
                    after_filter,
                    use_container_width=True
                )

            st.metric(
                "Average Pixel Difference",
                f"{filter_difference:.3f}"
            )

            with st.expander("View Amplified Difference Image"):

                st.write(
                    "Differences are amplified four times "
                    "to make subtle changes easier to see."
                )

                st.image(
                    difference_image,
                    use_container_width=True
                )


        # ==========================================
        # 17. EDGE DETECTION
        # ==========================================

        if edge_method != "None":

            st.markdown("---")
            st.subheader("📐 Edge Detection Analysis")

            if edge_source == "Original Image":

                edge_input_image = image_array.copy()

            else:

                edge_input_image = processed_image.copy()

            edge_image = None

            if edge_method == "Sobel":

                edge_image = sobel_edge_detection(
                    edge_input_image
                )

            elif edge_method == "Prewitt":

                edge_image = prewitt_edge_detection(
                    edge_input_image
                )

            elif edge_method == "Canny":

                if canny_low >= canny_high:

                    st.warning(
                        "The low threshold must be smaller "
                        "than the high threshold."
                    )

                else:

                    edge_image = canny_edge_detection(
                        edge_input_image,
                        canny_low,
                        canny_high
                    )

            if edge_image is not None:

                st.info(
                    f"Algorithm: {edge_method} | "
                    f"Input: {edge_source}"
                )

                if edge_method == "Canny":

                    st.caption(
                        f"Low threshold: {canny_low} | "
                        f"High threshold: {canny_high}"
                    )

                edge_col1, edge_col2 = st.columns(2)

                with edge_col1:

                    st.markdown("**Input Image**")

                    st.image(
                        edge_input_image,
                        use_container_width=True
                    )

                with edge_col2:

                    st.markdown("**Detected Edges**")

                    st.image(
                        edge_image,
                        use_container_width=True
                    )

                st.success(
                    f"{edge_method} detection completed successfully."
                )


        # ==========================================
        # 18. APPLIED ADJUSTMENTS
        # ==========================================

        st.markdown("---")
        st.subheader("⚙️ Applied Adjustments")

        summary1, summary2, summary3 = st.columns(3)

        summary1.metric("Brightness", brightness_value)
        summary2.metric("Contrast", contrast_value)
        summary3.metric("Gamma", gamma_value)

        st.write(
            "**Histogram Equalization:**",
            "Enabled" if equalization_enabled else "Disabled"
        )

        st.write("**Filtering Method:**", filter_method)

        if filter_method != "None":

            st.write(
                "**Kernel Size:**",
                f"{kernel_size} × {kernel_size}"
            )

        st.write(
            "**Grayscale:**",
            "Enabled" if grayscale_enabled else "Disabled"
        )

        st.write(
            "**Negative:**",
            "Enabled" if negative_enabled else "Disabled"
        )

        st.write(
            "**Edge Detection:**",
            edge_method
        )


        # ==========================================
        # 19. HISTOGRAM ANALYSIS
        # ==========================================

        st.markdown("---")
        st.subheader("📊 Histogram Analysis")

        hist_col1, hist_col2 = st.columns(2)

        with hist_col1:

            st.markdown("**Original Histogram**")

            original_hist = create_histogram_plot(
                image_array
            )

            st.pyplot(
                original_hist,
                use_container_width=True
            )

            plt.close(original_hist)

        with hist_col2:

            st.markdown("**Processed Histogram**")

            processed_hist = create_histogram_plot(
                processed_image
            )

            st.pyplot(
                processed_hist,
                use_container_width=True
            )

            plt.close(processed_hist)


        with st.expander("View Histogram Details"):

            original_values = calculate_histogram(
                image_array
            )

            processed_values = calculate_histogram(
                processed_image
            )

            detail1, detail2 = st.columns(2)

            with detail1:

                st.write("Original Histogram Shape")
                st.code(str(original_values.shape))

                st.write("Original Pixel Count")
                st.code(str(int(original_values.sum())))

            with detail2:

                st.write("Processed Histogram Shape")
                st.code(str(processed_values.shape))

                st.write("Processed Pixel Count")
                st.code(str(int(processed_values.sum())))


        # ==========================================
        # 20. IMAGE INFORMATION
        # ==========================================

        with st.expander("🖼️ Image Information"):

            st.write("Width:", width, "pixels")
            st.write("Height:", height, "pixels")

            st.write(
                "Total Pixels:",
                f"{width * height:,}"
            )

            st.write(
                "Original Array Shape:",
                image_array.shape
            )

            st.write(
                "Processed Array Shape:",
                processed_image.shape
            )

            st.write(
                "Image Format:",
                uploaded_file.type
            )


        # ==========================================
        # 21. DOWNLOAD
        # ==========================================

        st.markdown("---")
        st.subheader("📥 Download Your Result")

        result_image = Image.fromarray(
            processed_image
        )

        image_bytes = io.BytesIO()

        result_image.save(
            image_bytes,
            format="PNG"
        )

        st.download_button(
            label="⬇️ Download Processed Image",
            data=image_bytes.getvalue(),
            file_name="enhanced_image.png",
            mime="image/png",
            use_container_width=True
        )

        st.success(
            "Your image has been processed successfully!"
        )


    except Exception as error:

        st.error(
            f"Unable to process the image: {error}"
        )


# ==========================================
# 22. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        <strong>ImageLab</strong><br>
        Smart Image Enhancement and Analysis System<br>
        Group 5 | Computer Science<br>
        Built with Python · OpenCV · NumPy · Streamlit
    </div>
    """,
    unsafe_allow_html=True
)