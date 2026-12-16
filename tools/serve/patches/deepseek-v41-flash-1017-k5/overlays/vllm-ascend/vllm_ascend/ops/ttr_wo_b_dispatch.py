"""Input contract of the 1017 BK256 WO-B projection."""

TARGET_PREFIXES = frozenset(f'model.layers.{i}.self_attn.wo_b' for i in range(40))
OUTPUT_WIDTH = 5120
INPUT_WIDTH = 2048
ROW_TILE = 128
COLUMN_TILE = 256
REDUCTION_TILE = 256
FRACTAL_SIZE = 16
MAX_AXIS = 65535
MAX_ROWS = MAX_AXIS // ROW_TILE * ROW_TILE


def target_layer(layer):
    return getattr(layer, 'prefix', None) in TARGET_PREFIXES and getattr(layer, 'tp_size', None) == 4


def accepts_weight(w, *, bf16, get_format, full_row_tiles=False, variable_tiles=False):
    if len(w.shape) != 2 or w.device.type != 'npu' or w.dtype != bf16:
        return False
    columns, width = w.shape
    if full_row_tiles or variable_tiles:
        column_alignment = FRACTAL_SIZE if variable_tiles else COLUMN_TILE
        width_alignment = FRACTAL_SIZE if variable_tiles else REDUCTION_TILE
        if (not 0 < columns <= MAX_AXIS or columns % column_alignment
                or not 0 < width <= MAX_AXIS or width % width_alignment):
            return False
    elif (columns, width) != (OUTPUT_WIDTH, INPUT_WIDTH):
        return False
    if w.storage_offset() or not w.is_contiguous() or get_format(w) != 29:
        return False
    return w.untyped_storage().nbytes() == columns * width * 2


def accepts(x, w, *, bf16, get_format, full_row_tiles=False, pad_tail=False, variable_tiles=False):
    if len(x.shape) != 2 or len(w.shape) != 2 or x.shape[1] != w.shape[1]:
        return False
    rows = x.shape[0]
    # The sealed legacy profile measured 3072 rows. New overlays use the
    # physical wide BK256 kernel's full-tile ABI.
    if variable_tiles:
        if not 0 < rows <= MAX_AXIS:
            return False
    elif full_row_tiles:
        if not 0 < rows <= MAX_ROWS or (rows % ROW_TILE and not pad_tail):
            return False
    elif rows != 3072:
        return False
    if x.device.type != 'npu' or w.device != x.device or x.dtype != bf16:
        return False
    if x.storage_offset() or not x.is_contiguous() or get_format(x) not in (0, 2):
        return False
    if x.untyped_storage().nbytes() < rows * x.shape[1] * 2:
        return False
    return accepts_weight(w, bf16=bf16, get_format=get_format,
                          full_row_tiles=full_row_tiles, variable_tiles=variable_tiles)
