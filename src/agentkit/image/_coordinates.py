RECTANGLE_ORDER = "x1, y1 >= 0, x2 > x1, y2 > y1"


def rectangle_bounds(width: int, height: int) -> str:
    return f"x2 <= {width}, y2 <= {height} (exclusive edges)"
