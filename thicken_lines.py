import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from skimage.graph import MCP_Geometric
from skimage.morphology import skeletonize

type Mask = npt.NDArray[np.bool_]
type FloatArray = npt.NDArray[np.float32]
type ByteImage = npt.NDArray[np.uint8]
type Color = npt.NDArray[np.float32]
type PixelPosition = tuple[int, ...]

# All input images are assumed to have a white background. Line detection,
# anti-aliasing recovery, and faintness contrast are all measured against it.
BACKGROUND_COLOR_BGR = np.array((255, 255, 255), dtype=np.float32)

LINE_THICKNESS_MULTIPLE = 4.0

MIN_CONTRAST_RATIO = 2.5  # so we give faint colors a dash to help them jump out
DASH_COLOR_BGR = (0, 0, 0)
DASH_LENGTH_PX = 9
DASH_GAP_PX = 7
DASH_THICKNESS_PX = 1  # before scaling by LINE_THICKNESS_MULTIPLE
DASH_RAISE_PX = 1.5  # before scaling by LINE_THICKNESS_MULTIPLE
MAX_VERTICAL_LINE_DRIFT_PX = 1

MIN_DRAWING_EXTENT_PX = 40
MIN_STROKE_EXTENT_PX = 12
MAX_STROKE_THICKNESS_PX = 7
FILL_EDGE_MARGIN_PX = 3
FILL_BLUR_MARGIN_PX = 8
MIN_AXIS_ALIGNED_LINE_PX = 25

FOREGROUND_COLOR_DISTANCE = 30
SAME_COLOR_DISTANCE = 60
BLEND_COLOR_DISTANCE = 30
MIN_PIXELS_PER_COLOR = 60

SUPERSAMPLE = 4


@dataclass
class Stroke:
    color: Color
    coverage: FloatArray
    contrast_ratio: float

    @property
    def is_faint(self) -> bool:
        return self.contrast_ratio < MIN_CONTRAST_RATIO


def disk(diameter: float) -> ByteImage:
    size = max(1, round(diameter))
    # Structuring element: the small "brush" shape that morphological operations sweep
    # over an image. A round brush treats lines at every angle equally.
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)).astype(np.uint8)


def dilate(mask: Mask, diameter: float) -> Mask:
    # Dilation: every "on" pixel grows into a copy of the brush, so shapes get fatter
    # by half the brush width on each side.
    return cv2.dilate(mask.astype(np.uint8), disk(diameter)).astype(bool)


def color_distance(pixels: FloatArray, color: FloatArray) -> FloatArray:
    distances: FloatArray = np.linalg.norm(pixels - color, axis=-1)
    return distances


def most_common_color(pixels: FloatArray) -> Color:
    colors, counts = np.unique(
        pixels.reshape(-1, 3), axis=0, return_counts=True)
    most_common: Color = colors[counts.argmax()].astype(np.float32)
    return most_common


def relative_luminance(color_bgr: Color) -> float:
    srgb = color_bgr / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92,
                      ((srgb + 0.055) / 1.055) ** 2.4)
    return float(linear @ (0.0722, 0.7152, 0.2126))


def contrast_ratio(color_a: Color, color_b: Color) -> float:
    darker, lighter = sorted(
        (relative_luminance(color_a), relative_luminance(color_b)))
    return (lighter + 0.05) / (darker + 0.05)


def keep_large_components(mask: Mask, min_extent: int) -> Mask:
    # Connected components: group touching pixels into separate blobs and measure each.
    # Blob size is what tells small, isolated text characters from long plotted lines.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    extents = stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(axis=1)
    is_large = extents >= min_extent
    is_large[0] = False
    return is_large[labels.astype(np.intp)]


def find_filled_regions(mask: Mask) -> Mask:
    # Opening (shrink, then regrow): anything thinner than the brush vanishes and never
    # comes back, so thin lines disappear and only solid shaded areas survive.
    return cv2.morphologyEx(mask.astype(np.uint8),
                            cv2.MORPH_OPEN, disk(MAX_STROKE_THICKNESS_PX + 2)).astype(bool)


def expand(mask: Mask, margin: int) -> Mask:
    return dilate(mask, 2 * margin + 1)


def find_axis_aligned_lines(mask: Mask) -> Mask:
    source = mask.astype(np.uint8)
    # Directional opening: with a long, 1-pixel-high brush, only horizontal runs at least
    # as long as the brush survive.
    horizontal = cv2.morphologyEx(source, cv2.MORPH_OPEN, np.ones(
        (1, MIN_AXIS_ALIGNED_LINE_PX), np.uint8))
    # The same idea with the brush turned upright, which keeps only vertical runs.
    vertical = cv2.morphologyEx(source, cv2.MORPH_OPEN, np.ones(
        (MIN_AXIS_ALIGNED_LINE_PX, 1), np.uint8))
    return horizontal.astype(bool) | vertical.astype(bool)


def find_tapering_fill_tips(shading: Mask, filled: Mask) -> Mask:
    candidates = (shading & ~find_axis_aligned_lines(shading)) | filled
    # Connected components again, this time to learn which pixels are joined to a shaded
    # area: a narrow tip that touches the shading belongs to it and is not a line.
    _, labels = cv2.connectedComponents(
        candidates.astype(np.uint8), connectivity=8)
    return candidates & np.isin(labels, np.unique(labels[filled])) & ~filled


def blend_with_background(pixels: FloatArray, color: Color) -> tuple[FloatArray, Mask]:
    # Assumes a white background: edge pixels are read as a mix of line color and white.
    direction = color - BACKGROUND_COLOR_BGR
    projection = (pixels - BACKGROUND_COLOR_BGR) @ direction / \
        (direction @ direction)
    opacity = np.clip(projection, 0, 1).astype(np.float32)
    is_blend = color_distance(pixels, BACKGROUND_COLOR_BGR +
                              opacity[..., None] * direction) < BLEND_COLOR_DISTANCE
    return opacity, is_blend


def find_strokes(pixels: FloatArray) -> list[Stroke]:
    # Assumes a white background: anything sufficiently non-white is drawn content.
    foreground = color_distance(
        pixels, BACKGROUND_COLOR_BGR) > FOREGROUND_COLOR_DISTANCE
    unassigned = keep_large_components(foreground, MIN_DRAWING_EXTENT_PX)
    strokes = []

    while np.count_nonzero(unassigned) >= MIN_PIXELS_PER_COLOR:
        dominant_color = most_common_color(pixels[unassigned])
        same_color = unassigned & (color_distance(
            pixels, dominant_color) < SAME_COLOR_DISTANCE)
        _, is_blend = blend_with_background(pixels, dominant_color)
        filled = find_filled_regions(same_color)
        fill_tips = find_tapering_fill_tips(unassigned & is_blend, filled)
        blurred_edges = is_blend & (
            dilate(same_color, 5) | expand(filled, FILL_BLUR_MARGIN_PX))
        unassigned &= ~(same_color | blurred_edges |
                        expand(fill_tips, 1) & is_blend)

        not_fill = same_color & ~expand(
            filled, FILL_EDGE_MARGIN_PX) & ~fill_tips
        core = keep_large_components(not_fill, MIN_STROKE_EXTENT_PX)
        if np.count_nonzero(core) < MIN_PIXELS_PER_COLOR:
            continue

        color = most_common_color(pixels[core])
        opacity, is_blend = blend_with_background(pixels, color)
        coverage = np.where(core | (is_blend & dilate(core, 3)), opacity, 0)
        strokes.append(
            Stroke(color, coverage, contrast_ratio(color, BACKGROUND_COLOR_BGR)))

    return sorted(strokes, key=lambda stroke: stroke.contrast_ratio, reverse=True)


def supersampled_mask(coverage: FloatArray) -> Mask:
    # Upsampling with interpolation: soft (anti-aliased) edge pixels encode where the edge
    # falls within a pixel, so enlarging before thresholding recovers a smoother outline.
    enlarged = cv2.resize(coverage, None, fx=SUPERSAMPLE,
                          fy=SUPERSAMPLE, interpolation=cv2.INTER_LINEAR)
    return enlarged > 0.5


def typical_thickness(mask: Mask, skeleton: Mask) -> float:
    # Distance transform: each pixel in the shape gets its distance to the
    # nearest edge.  Along a line's centerline (its skeleton or "spine"), that
    # distance is half the line's thickness.
    distance_to_edge = cv2.distanceTransform(
        mask.astype(np.uint8), cv2.DIST_L2, 5)
    return 2 * float(np.median(distance_to_edge[skeleton]))


def distance_along_path(path: Mask) -> npt.NDArray[np.float64]:
    costs = np.where(path, 1.0, np.inf)

    def distances_from(start: PixelPosition) -> npt.NDArray[np.float64]:
        distances, _ = MCP_Geometric(costs).find_costs([start])
        return np.where(path, distances, -1)

    any_point = tuple(np.argwhere(path)[0])
    from_any_point = distances_from(any_point)
    path_end = tuple(int(index) for index in np.unravel_index(
        from_any_point.argmax(), path.shape))
    return distances_from(path_end)


def dashed(skeleton: Mask) -> Mask:
    dash_length = DASH_LENGTH_PX * SUPERSAMPLE
    dash_period = (DASH_LENGTH_PX + DASH_GAP_PX) * SUPERSAMPLE
    dashes = np.zeros_like(skeleton)
    # Connected components: split the centerlines (the "spines" or skeletons)
    # into separate paths, so that each one gets its own dash pattern and can be
    # checked for being vertical.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        skeleton.astype(np.uint8), connectivity=8)

    for label in range(1, count):
        left, top, width, height, _ = stats[label]
        is_vertical = width <= MAX_VERTICAL_LINE_DRIFT_PX * SUPERSAMPLE < height
        if is_vertical:
            # We are refusing to "dash" vertical lines because they are likely to
            # be axis markers rather than the curve of "f(x)" function and the like.
            continue
        region = np.s_[top:top + height, left:left + width]
        path = labels[region] == label
        dashes[region] |= path & (distance_along_path(
            path) % dash_period < dash_length)

    scaled_thickness = DASH_THICKNESS_PX * LINE_THICKNESS_MULTIPLE
    return dilate(dashes, scaled_thickness * SUPERSAMPLE)


def raise_vertically(mask: Mask, pixels: int) -> Mask:
    raised = np.zeros_like(mask)
    raised[:-pixels] = mask[pixels:]
    return raised


def paint_our_newly_emphasized_line(
        canvas: FloatArray, supersampled: Mask, color: Color | tuple[int, int, int]) -> None:
    height, width = canvas.shape[:2]
    # Area-averaged downsampling: each final pixel becomes the fraction of it the shape
    # covers. Using that fraction as opacity gives smooth, anti-aliased edges.
    # The downsampling is triggered by the target canvas size (width, height),
    # which is smaller than the supersampled input. INTER_AREA is what
    # selects area averaging as the way to shrink, which is "smoothest" (as compared
    # to other options like INTER_NEAREST or INTER_CUBIC).
    opacity = cv2.resize(supersampled.astype(
        np.float32), (width, height), interpolation=cv2.INTER_AREA)[..., None]
    # canvas[:] = ... overwrites the pixels inside the existing canvas, so
    # our caller sees the change even though we have no explicit 'return'.
    canvas[:] = canvas * (1 - opacity) + np.asarray(color,
                                                    dtype=np.float32) * opacity


def emphasize_lines(pixels: ByteImage) -> ByteImage:
    canvas = pixels.astype(np.float32)
    strokes = find_strokes(canvas.copy())
    dash_masks = []

    for stroke in strokes:
        mask = supersampled_mask(stroke.coverage)
        # A skeleton is the "spine" or centerline. A kind of "1 dimensional" trace
        # of a thing that otherwise would have thickness to it.
        skeleton = skeletonize(mask)
        added_thickness = (LINE_THICKNESS_MULTIPLE - 1) * \
            typical_thickness(mask, skeleton)
        paint_our_newly_emphasized_line(canvas, dilate(
            mask, added_thickness + 1), stroke.color)
        if stroke.is_faint:
            scaled_raise = DASH_RAISE_PX * LINE_THICKNESS_MULTIPLE
            dash_masks.append(raise_vertically(
                dashed(skeleton), round(scaled_raise * SUPERSAMPLE)))

    for dash_mask in dash_masks:
        paint_our_newly_emphasized_line(canvas, dash_mask, DASH_COLOR_BGR)

    # Blending was done in fractional numbers for accuracy, but image files store each
    # color channel as a whole number from 0 to 255 (8 bits). To convert back safely:
    #   round:  go to the nearest whole number, since converting alone would drop the
    #           fraction and slightly darken the image.
    #   clip:   force any stray value into 0-255, since an out-of-range value could wrap
    #           around (e.g. 256 becoming 0, turning a bright pixel dark).
    #   astype: store the result as 8-bit integers.
    return canvas.round().clip(0, 255).astype(np.uint8)


def back_up_to_temp_dir(image_path: Path) -> Path:
    with tempfile.NamedTemporaryFile(
            prefix=f"{image_path.stem}.original.",
            suffix=image_path.suffix, delete=False) as backup:
        backup_path = Path(backup.name)
    shutil.copy2(image_path, backup_path)
    return backup_path


def process_in_place(image_path: Path) -> None:
    # A raster image is a grid of pixels, each holding color channel intensities and
    # sometimes an alpha channel, which is preserved here.
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        sys.exit(f"Cannot read image: {image_path}")
    if image.dtype != np.uint8:
        sys.exit(f"Only 8-bit images are supported: {image_path}")
    if image.ndim == 2:
        # Color space conversion: repeat the single gray intensity across three channels, so
        # the color-based steps work on grayscale images too.
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    backup_path = back_up_to_temp_dir(image_path)
    print(f"Original backed up to: {backup_path}")

    image[..., :3] = emphasize_lines(image[..., :3].astype(np.uint8))
    # Encoding: compress the pixel grid back into the image file format.
    if not cv2.imwrite(str(image_path), image):
        sys.exit(f"Cannot write image: {image_path}")
    print(f"Modified in place: {image_path}")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(f"Usage: {Path(sys.argv[0]).name} IMAGE_PATH")
    process_in_place(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
