import base64
import io
import time

import runpod
import torch
from transformers import CLIPModel, CLIPProcessor
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError
from rembg import new_session, remove


CANVAS_SIZE = 2000
AI_MAX_SIZE = 2000
BACKGROUND = (237, 241, 239)  # #EDF1EF
MARGIN = 150
JPEG_QUALITY = 90
MAX_IMAGE_BYTES = 25 * 1024 * 1024


print("Loading BiRefNet model...", flush=True)
model_started = time.time()
session = new_session("birefnet-general")
print(
    f"BiRefNet loaded in {time.time() - model_started:.1f}s",
    flush=True,
)


# ============================================================
# SMART IMAGE CLASSIFIER (CLIP)
# ============================================================

print("Loading CLIP classifier...", flush=True)
clip_started = time.time()
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
clip_model.eval()

SMART_PROMPTS = [
    # FULL GARMENT
    "A studio product photo showing an entire pair of jeans from waist to hems.",
    "A studio product photo showing an entire shirt including its full outline.",
    "A studio product photo showing an entire jacket including sleeves and hem.",
    "A studio product photo showing an entire coat from collar to bottom hem.",
    "A studio product photo showing an entire sweater including both sleeves.",
    "A studio product photo showing an entire pair of trousers from waist to hems.",

    # PARTIAL GARMENT / DETAIL
    "A cropped product photograph showing only part of a shirt.",
    "A close-up photograph of the upper half of a shirt.",
    "A cropped photograph of a garment with edges extending outside the frame.",
    "A close-up photograph of a clothing collar and buttons.",
    "A close-up photograph of a clothing pocket.",
    "A close-up photograph of a clothing brand label.",
    "A close-up photograph of a clothing size or care tag.",
    "A close-up photograph of denim fabric texture.",
    "A close-up photograph of clothing stitching or a seam.",
    "A close-up photograph of a button or zipper on clothing.",
    "A close-up photograph of clothing damage or defects.",
]

SMART_FULL_COUNT = 6

SMART_FULL_THRESHOLD = 0.60
SMART_MASK_SIZE = 640
SMART_EDGE_WIDTH = 8
SMART_EDGE_CONTACT_LIMIT = 0.08

with torch.inference_mode():
    clip_text_inputs = clip_processor(
        text=SMART_PROMPTS, return_tensors="pt", padding=True
    )
    clip_text_features = clip_model.get_text_features(**clip_text_inputs)
    clip_text_features = clip_text_features / clip_text_features.norm(
        dim=-1, keepdim=True
    )

print(f"CLIP loaded in {time.time() - clip_started:.1f}s", flush=True)


def garment_fits_frame(source: Image.Image) -> bool:
    """
    Tikrina, ar segmentuotas objektas nėra plačiai
    nukirstas ties originalios nuotraukos kraštais.
    """

    preview = source.copy()
    preview.thumbnail(
        (SMART_MASK_SIZE, SMART_MASK_SIZE),
        Image.Resampling.LANCZOS,
    )

    mask = remove(
        preview,
        session=session,
        only_mask=True,
    ).convert("L")

    # Pašaliname silpnus segmentavimo artefaktus.
    mask = mask.point(
        lambda value: 255 if value >= 128 else 0
    )

    bbox = mask.getbbox()

    if bbox is None:
        print("SMART MASK: no object detected", flush=True)
        return False

    width, height = mask.size
    edge = SMART_EDGE_WIDTH

    # Kiek foreground pikselių yra kiekviename krašte.
    left = mask.crop((0, 0, edge, height))
    right = mask.crop((width - edge, 0, width, height))
    top = mask.crop((0, 0, width, edge))
    bottom = mask.crop((0, height - edge, width, height))

    def coverage(region):
        histogram = region.histogram()
        foreground = histogram[255]
        return foreground / (region.width * region.height)

    contacts = {
        "left": coverage(left),
        "right": coverage(right),
        "top": coverage(top),
        "bottom": coverage(bottom),
    }

    clipped_edges = [
        name
        for name, value in contacts.items()
        if value > SMART_EDGE_CONTACT_LIMIT
    ]

    fits = len(clipped_edges) == 0

    print(
        f"SMART MASK: bbox={bbox}, "
        f"edges={contacts}, "
        f"clipped={clipped_edges}, "
        f"fits={fits}",
        flush=True,
    )

    return fits

def detect_image_type(source: Image.Image) -> str:

    image_inputs = clip_processor(
        images=source,
        return_tensors="pt",
    )

    with torch.inference_mode():

        image_features = clip_model.get_image_features(
            pixel_values=image_inputs["pixel_values"]
        )

        image_features = (
            image_features
            / image_features.norm(dim=-1, keepdim=True)
        )

        logits = 100.0 * (
            image_features @ clip_text_features.T
        )

        probabilities = logits.softmax(dim=-1)[0]

    full_score = probabilities[:SMART_FULL_COUNT].sum().item()
    detail_score = probabilities[SMART_FULL_COUNT:].sum().item()

    # CLIP pirmiausia atmeta aiškias detales.
    if full_score < SMART_FULL_THRESHOLD:

        selected = "simple"
        reason = "clip_detail"

    else:

        # Tikriname, ar drabužio kontūras telpa kadre.
        fits = garment_fits_frame(source)

        selected = "auto" if fits else "simple"
        reason = "complete_garment" if fits else "cropped_garment"

    print(
        f"SMART: full={full_score:.3f}, "
        f"detail={detail_score:.3f}, "
        f"selected={selected}, "
        f"reason={reason}",
        flush=True,
    )

    return selected


# ============================================================
# HELPERS
# ============================================================

def load_source_image(image_bytes: bytes) -> Image.Image:
    """
    Atidaro originalią nuotrauką ir sutvarko EXIF orientation.
    """

    try:
        source = Image.open(io.BytesIO(image_bytes))
        source = ImageOps.exif_transpose(source).convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("Input is not a valid image.") from exc

    if source.width < 10 or source.height < 10:
        raise ValueError("Image dimensions are too small.")

    return source


def save_jpeg(image: Image.Image) -> bytes:
    """
    Išsaugo galutinį rezultatą kaip JPEG.
    """

    output = io.BytesIO()

    image.save(
        output,
        format="JPEG",
        quality=JPEG_QUALITY,
        optimize=True,
        progressive=True,
    )

    return output.getvalue()


# ============================================================
# AUTO MODE
# Visos SMART atpazintos pilno drabuzio nuotraukos
# BiRefNet + background removal + Auto Fit
# ============================================================

def process_auto(source: Image.Image) -> tuple[bytes, str]:

    ai_image = source.copy()

    ai_image.thumbnail(
        (AI_MAX_SIZE, AI_MAX_SIZE),
        Image.Resampling.LANCZOS,
    )

    # --------------------------------------------------------
    # AI background removal
    # --------------------------------------------------------

    cutout = remove(
        ai_image,
        session=session,
    ).convert("RGBA")

    alpha = cutout.getchannel("A")

    alpha = alpha.filter(
        ImageFilter.MinFilter(5)
    )

    cutout.putalpha(alpha)

    bbox = alpha.getbbox()

    if bbox is None:
        raise ValueError(
            "AI could not detect a product in the image."
        )

    cutout = cutout.crop(bbox)

    if cutout.width <= 0 or cutout.height <= 0:
        raise ValueError(
            "Detected product area is empty."
        )

    # --------------------------------------------------------
    # Nustatome LONG / NORMAL
    # --------------------------------------------------------

    aspect_ratio = cutout.height / cutout.width

    is_long = aspect_ratio >= 1.65

    if is_long:

        max_width = int(CANVAS_SIZE * 0.85)
        max_height = int(CANVAS_SIZE * 0.94)

        mode = "LONG"

    else:

        max_width = CANVAS_SIZE - (MARGIN * 2)
        max_height = CANVAS_SIZE - (MARGIN * 2)

        mode = "NORMAL"

    print(
        f"AUTO: detected object "
        f"{cutout.width}x{cutout.height}, "
        f"ratio={aspect_ratio:.2f}, "
        f"mode={mode}",
        flush=True,
    )

    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    scale = min(
        max_width / cutout.width,
        max_height / cutout.height,
    )

    new_width = max(
        1,
        round(cutout.width * scale),
    )

    new_height = max(
        1,
        round(cutout.height * scale),
    )

    cutout = cutout.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    # --------------------------------------------------------
    # Background canvas
    # --------------------------------------------------------

    canvas = Image.new(
        "RGB",
        (CANVAS_SIZE, CANVAS_SIZE),
        BACKGROUND,
    )

    x = (
        CANVAS_SIZE - cutout.width
    ) // 2

    y = (
        CANVAS_SIZE - cutout.height
    ) // 2

    canvas.paste(
        cutout,
        (x, y),
        cutout,
    )

    return save_jpeg(canvas), mode

# ============================================================
# DETAIL MODE
# Background removal without object zoom or bbox cropping
# ============================================================

def process_detail(
    source: Image.Image,
    keep_edge: str = "bottom",
) -> tuple[bytes, str]:

    if keep_edge not in {"bottom", "top"}:
        raise ValueError(
            f"Invalid DETAIL edge: {keep_edge}"
        )

    original = source.copy()

    original.thumbnail(
        (AI_MAX_SIZE, AI_MAX_SIZE),
        Image.Resampling.LANCZOS,
    )

    # --------------------------------------------------------
    # 1. REMOVE BACKGROUND
    # --------------------------------------------------------

    cutout = remove(
        original,
        session=session,
    ).convert("RGBA")

    alpha = cutout.getchannel("A")
    alpha = alpha.filter(ImageFilter.MinFilter(3))
    cutout.putalpha(alpha)

    bbox = alpha.getbbox()

    if bbox is None:
        raise ValueError(
            "DETAIL: AI could not detect the product."
        )

    left, top, right, bottom = bbox

    # --------------------------------------------------------
    # 2. CROP ONLY THE FREE EDGES
    # --------------------------------------------------------

    if keep_edge == "bottom":

        # DETAIL TOP
        # Keep original bottom boundary.
        crop_box = (
            left,
            top,
            right,
            original.height,
        )

        mode = "DETAIL_TOP"

    else:

        # DETAIL BOTTOM
        # Keep original top boundary.
        crop_box = (
            left,
            0,
            right,
            bottom,
        )

        mode = "DETAIL_BOTTOM"

    cutout = cutout.crop(crop_box)

    if cutout.width <= 0 or cutout.height <= 0:
        raise ValueError(
            "DETAIL: Empty cropped image."
        )

    # --------------------------------------------------------
    # 3. SCALE TO FILL THE REQUIRED AREA
    # --------------------------------------------------------

    target_width = CANVAS_SIZE - (MARGIN * 2)
    target_height = CANVAS_SIZE - MARGIN

    scale = max(
        target_width / cutout.width,
        target_height / cutout.height,
    )

    new_width = max(
        1,
        round(cutout.width * scale),
    )

    new_height = max(
        1,
        round(cutout.height * scale),
    )

    cutout = cutout.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    # --------------------------------------------------------
    # 4. CREATE CANVAS
    # --------------------------------------------------------

    canvas = Image.new(
        "RGB",
        (CANVAS_SIZE, CANVAS_SIZE),
        BACKGROUND,
    )

    # Center horizontally.
    x = (CANVAS_SIZE - cutout.width) // 2

    if keep_edge == "bottom":

        # DETAIL TOP:
        # 150 px above waistband.
        # Legs extend beyond bottom canvas boundary.
        y = MARGIN

    else:

        # DETAIL BOTTOM:
        # Legs extend beyond top canvas boundary.
        # 150 px below hems.
        y = CANVAS_SIZE - MARGIN - cutout.height

    # --------------------------------------------------------
    # 5. PASTE (CANVAS CLIPS OVERFLOW)
    # --------------------------------------------------------

    canvas.paste(
        cutout,
        (x, y),
        cutout,
    )

    print(
        f"{mode}: "
        f"source={source.width}x{source.height}, "
        f"crop={crop_box}, "
        f"resized={cutout.width}x{cutout.height}, "
        f"position=({x},{y})",
        flush=True,
    )

    return save_jpeg(canvas), mode

def process_simple(source: Image.Image) -> tuple[bytes, str]:
    """
    SIMPLE režimas:
    - Jokio BiRefNet
    - Jokio fono šalinimo
    - Jokio išplaukinto fono
    - Originali nuotrauka užpildo visą kvadratą
    - Kraštai apkerpami tik tiek, kiek reikia
    - Galutinis dydis 2000x2000
    """

    original = source.convert("RGB")

    canvas = ImageOps.fit(
        original,
        (CANVAS_SIZE, CANVAS_SIZE),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )

    print(
        f"SIMPLE: {source.width}x{source.height} "
        f"-> {CANVAS_SIZE}x{CANVAS_SIZE}, "
        f"center crop, no AI, no blur",
        flush=True,
    )

    return save_jpeg(canvas), "SIMPLE"

# ============================================================
# REMOVE BG ONLY
# Remove background, center garment, preserve proportions
# ============================================================


def process_remove_bg_only(source: Image.Image) -> tuple[bytes, str]:
    """
    Remove background only.
    Center garment only when needed and safe.
    No cropping, zooming or additional margins.
    """

    original = source.copy()

    if original.width != original.height:
        raise ValueError(
            "REMOVE_BG_ONLY requires a square 1:1 image."
        )

    original = original.resize(
        (CANVAS_SIZE, CANVAS_SIZE),
        Image.Resampling.LANCZOS,
    )

    # Remove background
    cutout = remove(
        original,
        session=session,
    ).convert("RGBA")

    alpha = cutout.getchannel("A")
    bbox = alpha.getbbox()

    if bbox is None:
        raise ValueError(
            "REMOVE_BG_ONLY: No product detected."
        )

    left, top, right, bottom = bbox

    # Calculate optional centering
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2

    dx = round(CANVAS_SIZE / 2 - center_x)
    dy = round(CANVAS_SIZE / 2 - center_y)

    # Ignore insignificant differences (2% of canvas)
    tolerance = round(CANVAS_SIZE * 0.02)

    if abs(dx) <= tolerance:
        dx = 0

    if abs(dy) <= tolerance:
        dy = 0

    # Never move any detected garment pixel outside canvas
    dx = max(-left, min(dx, CANVAS_SIZE - right))
    dy = max(-top, min(dy, CANVAS_SIZE - bottom))

    # Create uniform background
    canvas = Image.new(
        "RGB",
        (CANVAS_SIZE, CANVAS_SIZE),
        BACKGROUND,
    )

    canvas.paste(
        cutout,
        (dx, dy),
        cutout,
    )

    print(
        f"REMOVE_BG_ONLY: bbox={bbox}, "
        f"shift=({dx},{dy})",
        flush=True,
    )

    return save_jpeg(canvas), "REMOVE_BG_ONLY"


# ============================================================
# MAIN PROCESSOR
# ============================================================

def process_image(
    image_bytes: bytes,
    requested_mode: str = "smart",
) -> tuple[bytes, str]:

    source = load_source_image(
        image_bytes
    )

    requested_mode = (
        requested_mode or "smart"
    ).strip().lower()

    # SMART selects processing automatically for every image.
    if requested_mode == "smart":
        requested_mode = detect_image_type(source)

    if requested_mode == "remove_bg_only":
        return process_remove_bg_only(source)

    if requested_mode == "detail":

        return process_detail(
            source,
            keep_edge="bottom",
        )
    
    if requested_mode == "detail_bottom":
    
        return process_detail(
            source,
            keep_edge="top",
        )

    # --------------------------------------------------------
    # SIMPLE
    # --------------------------------------------------------

    if requested_mode == "simple":

        return process_simple(
            source
        )

    # --------------------------------------------------------
    # AUTO
    # --------------------------------------------------------

    if requested_mode == "auto":

        return process_auto(
            source
        )

    raise ValueError(
        f"Unsupported processing mode: {requested_mode}"
    )


# ============================================================
# RUNPOD HANDLER
# ============================================================

def handler(event):

    started = time.time()

    try:

        job_input = (
            event.get("input") or {}
        )

        image_b64 = job_input.get(
            "image_base64"
        )

        requested_mode = (
            job_input.get("mode") or "smart"
        )

        # ----------------------------------------------------
        # Validate mode
        # ----------------------------------------------------

        if requested_mode not in {
            "auto",
            "simple",
            "smart",
            "detail",
            "detail_bottom",
            "REMOVE_BG_ONLY",
        }:

            return {
                "ok": False,
                "error": (
                    f"Invalid mode: "
                    f"{requested_mode}"
                ),
            }

        print(
            f"Processing image with "
            f"requested mode={requested_mode}",
            flush=True,
        )

        # ----------------------------------------------------
        # Validate image
        # ----------------------------------------------------

        if (
            not image_b64
            or not isinstance(image_b64, str)
        ):

            return {
                "ok": False,
                "error": (
                    "Missing input.image_base64"
                ),
            }

        # Priimame ir:
        #
        # gryną base64
        #
        # ir:
        #
        # data:image/jpeg;base64,...
        #

        if (
            image_b64.startswith("data:")
            and "," in image_b64
        ):

            image_b64 = image_b64.split(
                ",",
                1,
            )[1]

        try:

            image_bytes = base64.b64decode(
                image_b64,
                validate=True,
            )

        except Exception:

            return {
                "ok": False,
                "error": "Invalid base64 image",
            }

        if not image_bytes:

            return {
                "ok": False,
                "error": "Image is empty",
            }

        if len(image_bytes) > MAX_IMAGE_BYTES:

            return {
                "ok": False,
                "error": (
                    "Image exceeds 25 MB limit"
                ),
            }

        # ----------------------------------------------------
        # PROCESS
        # ----------------------------------------------------

        result, actual_mode = process_image(
            image_bytes,
            requested_mode=requested_mode,
        )

        seconds = (
            time.time() - started
        )

        print(
            f"Finished mode={requested_mode} "
            f"in {seconds:.2f}s",
            flush=True,
        )

        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        return {
            "ok": True,
            "image_base64": base64.b64encode(
                result
            ).decode("ascii"),
            "content_type": "image/jpeg",
            "mode": actual_mode,
            "requested_mode": requested_mode,
            "processing_seconds": round(
                seconds,
                2,
            ),
        }

    except ValueError as exc:

        return {
            "ok": False,
            "error": str(exc),
        }

    except Exception as exc:

        print(
            f"Auto Fit error: {exc}",
            flush=True,
        )

        return {
            "ok": False,
            "error": (
                "Image processing failed"
            ),
        }


# ============================================================
# START RUNPOD SERVERLESS
# ============================================================

if __name__ == "__main__":

    runpod.serverless.start(
        {
            "handler": handler,
        }
    )
