import numpy as np
from PIL import Image
from scipy import ndimage


OPERATORS = ('fill', 'blur')


def load_image(path, size):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB').resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0


def load_mask(path, size):
    with Image.open(path) as mask:
        return np.asarray(mask.convert('L').resize((size, size), Image.NEAREST)) > 0


def box_mask(box, size):
    x0, y0, x1, y1 = [int(round(float(v) * size)) for v in box.split(',')]
    mask = np.zeros((size, size), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def to_pil(array):
    return Image.fromarray((np.clip(array, 0.0, 1.0) * 255).round().astype(np.uint8))


def case_array(case, args):
    image = load_image(case['path'], args.image_size)
    if case['marker']:
        image[box_mask(case['marker'], args.image_size)] = args.marker_intensity
    return image


def case_image(case, args):
    return to_pil(case_array(case, args))


def region(case, kind, args):
    if kind == 'F':
        return load_mask(case['finding_mask'], args.image_size) if case['finding_mask'] else None
    if case['marker']:
        return box_mask(case['marker'], args.image_size)
    if case['shortcut_mask']:
        return ndimage.binary_dilation(load_mask(case['shortcut_mask'], args.image_size), iterations=args.ink_dilation)
    return None


def mask_region(image, mask, operator, args):
    if operator == 'fill':
        ring = ndimage.binary_dilation(mask, iterations=args.ring) & ~mask
        fill = np.median(image[ring], axis=0) if ring.any() else image.reshape(-1, 3).mean(0)
    else:
        fill = ndimage.gaussian_filter(image, sigma=(args.blur_sigma, args.blur_sigma, 0))
    alpha = np.maximum(mask, ndimage.gaussian_filter(mask.astype(np.float32), args.feather))[..., None]
    return image * (1 - alpha) + fill * alpha


def control_offsets(target, avoid, n, border):
    ys, xs = np.nonzero(target)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    patch, size = target[y0:y1, x0:x1], target.shape[0]
    blocked = ndimage.binary_dilation(target | avoid, iterations=border)
    step = max(1, size // 64)
    candidates = []
    for ny in range(border, size - border - (y1 - y0) + 1, step):
        for nx in range(border, size - border - (x1 - x0) + 1, step):
            if not (blocked[ny:ny + y1 - y0, nx:nx + x1 - x0] & patch).any():
                candidates.append((abs(ny - y0) + abs(nx - x0), ny - y0, nx - x0))
    chosen, taken = [], np.zeros_like(target)
    for _, dy, dx in sorted(candidates):
        window = taken[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        if not (window & patch).any():
            window |= patch
            chosen.append((int(dy), int(dx)))
        if len(chosen) == n:
            return chosen
    return None


def find_offsets(case, kind, args):
    target = region(case, kind, args)
    if target is None or not target.any():
        return None
    other = region(case, 'S' if kind == 'F' else 'F', args)
    return control_offsets(target, other if other is not None else np.zeros_like(target), args.k_controls + 1, args.border)


def shifted(mask, dy, dx):
    out = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    out[ys + dy, xs + dx] = True
    return out


def response_views(case, kind, args, offsets, operator='fill', sham=True):
    image = case_array(case, args)
    target = region(case, kind, args)
    masks = [target] + [shifted(target, dy, dx) for dy, dx in offsets[:args.k_controls + int(sham)]]
    return [to_pil(mask_region(image, m, operator, args)) for m in masks]
