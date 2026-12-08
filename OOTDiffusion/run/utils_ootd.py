import numpy as np
import cv2
from PIL import Image, ImageDraw

label_map = {
    "background": 0,
    "hat": 1,
    "hair": 2,
    "sunglasses": 3,
    "upper_clothes": 4,
    "skirt": 5,
    "pants": 6,
    "dress": 7,
    "belt": 8,
    "left_shoe": 9,
    "right_shoe": 10,
    "head": 11,
    "left_leg": 12,
    "right_leg": 13,
    "left_arm": 14,
    "right_arm": 15,
    "bag": 16,
    "scarf": 17,
}


# 上装下摆位置：肩点→髋点连线的比例（0=肩，1=髋）。
# 旧值 0.88 接近髋部，短外套会被生成为覆盖整段上半身；0.72 更贴近常规上装。
HEM_RATIO_DEFAULT = 0.72
HEM_RATIO_MIN, HEM_RATIO_MAX = 0.45, 0.95

# 遮盖范围：
#   upper = 常规上装（下摆参考肩→髋，只覆盖上半身）
#   thigh = 长外套/风衣（下摆参考肩→膝，允许覆盖大腿）
#   full  = 连衣裙（沿用 Dress 全身 mask，不做水平裁剪）
#   lower = 裤装/半身裙（沿用 Lower-body 逻辑）
COVERAGE_UPPER = "upper"
COVERAGE_THIGH = "thigh"
COVERAGE_FULL = "full"
COVERAGE_LOWER = "lower"
VALID_COVERAGES = {COVERAGE_UPPER, COVERAGE_THIGH, COVERAGE_FULL, COVERAGE_LOWER}

# 常规上装是否覆盖整件原上衣。
#   True （默认）：mask 跟随人体解析出的整件原上衣，不再按 hem_ratio 水平截断。
#        原上衣（含罗纹下摆、袖口）全部进入重绘区，结果中不会残留旧衣服；
#        代价是新衣服长度基本由 mask 下沿决定，短款服装可能被画长。
#   False：恢复旧行为——按 hem_ratio 在肩→髋之间水平截断，用于 A/B 对比实验；
#        截断线以下的原上衣会被原样贴回（袖子下垂时袖口也在截断线以下）。
UPPER_FULL_COVERAGE = True

# 长款输入校验：膝/踝必须真实落在画面内，否则"肩→膝"衣长标尺会落空，
# 导致长风衣被静默生成为短外套。
_KNEE_INDICES = (9, 12)
_HIP_INDICES = (8, 11)
_SHOULDER_INDICES = (2, 5)
_KEYPOINT_SPACE_H = 512.0
_EDGE_VISIBLE_RATIO = 0.94  # 关键点 y 超过画面高度 94% 视为贴边/不可见


def get_long_coat_pose(keypoints):
    """解析长款所需关键点。

    返回 dict：
      ok=True  -> shoulder/hip/knee（512 坐标系）、hip_ratio（肩→髋占肩→膝的比例）
      ok=False -> reason（给用户看的中文原因）
    """
    if not isinstance(keypoints, dict) or "pose_keypoints_2d" not in keypoints:
        return {"ok": False, "reason": "未检测到人体关键点"}
    try:
        pose = np.array(keypoints["pose_keypoints_2d"], dtype=np.float32).reshape((-1, 2))
    except (ValueError, TypeError):
        return {"ok": False, "reason": "人体关键点数据异常"}
    if pose.shape[0] < 13:
        return {"ok": False, "reason": "人体关键点数量不足"}

    shoulder = _visible_median_y(pose, _SHOULDER_INDICES)
    hip = _visible_median_y(pose, _HIP_INDICES)
    knee = _visible_median_y(pose, _KNEE_INDICES)
    edge = _KEYPOINT_SPACE_H * _EDGE_VISIBLE_RATIO

    if shoulder is None:
        return {"ok": False, "reason": "未检测到肩部关键点"}
    if hip is None or hip <= shoulder:
        return {"ok": False, "reason": "未检测到髋部关键点"}
    if knee is None or knee <= hip:
        return {"ok": False, "reason": "膝盖不在画面内"}
    if knee >= edge:
        return {"ok": False, "reason": "膝盖贴近画面底部，无法确定长风衣衣长"}

    hip_ratio = (hip - shoulder) / max(knee - shoulder, 1.0)
    return {
        "ok": True,
        "shoulder": shoulder,
        "hip": hip,
        "knee": knee,
        "hip_ratio": float(min(HEM_RATIO_MAX, max(HEM_RATIO_MIN, hip_ratio))),
    }


# 手臂绘制线宽（384x512 坐标系）：固定值改为按双肩距离自适应。
# 原始 HD 的 60px 约对应肩宽 125px，因此比例取 0.48；DC 的 45px 约对应 0.38。
_ARM_WIDTH_DEFAULT = {"hd": 60, "dc": 45}
_ARM_WIDTH_RATIO = {"hd": 0.48, "dc": 0.38}
_ARM_WIDTH_RANGE = {"hd": (45, 75), "dc": (35, 60)}
# 长外套袖子更宽，手臂重绘区需要同步放大，避免原内搭袖子残留
_THIGH_ARM_RATIO_SCALE = 1.25
_THIGH_ARM_RANGE_SCALE = 1.2


def _adaptive_arm_width(model_type, pose, coverage=COVERAGE_UPPER):
    """按双肩距离自适应手臂线宽；长外套模式再放大，覆盖宽松袖子。"""
    fallback = _ARM_WIDTH_DEFAULT[model_type]
    if pose.shape[0] < 6:
        return fallback
    shoulder_r, shoulder_l = pose[2], pose[5]
    if not (shoulder_r[0] > 1 and shoulder_r[1] > 1 and
            shoulder_l[0] > 1 and shoulder_l[1] > 1):
        return fallback
    shoulder_width = float(np.hypot(shoulder_r[0] - shoulder_l[0],
                                    shoulder_r[1] - shoulder_l[1]))
    if shoulder_width < 10:
        return fallback
    ratio = _ARM_WIDTH_RATIO[model_type]
    lo, hi = _ARM_WIDTH_RANGE[model_type]
    if coverage == COVERAGE_THIGH:
        ratio *= _THIGH_ARM_RATIO_SCALE
        lo = int(round(lo * _THIGH_ARM_RANGE_SCALE))
        hi = int(round(hi * _THIGH_ARM_RANGE_SCALE))
    return int(round(min(hi, max(lo, shoulder_width * ratio))))


def _visible_median_y(pose, indices):
    """取可见关键点 y 的中位数，关键点缺失时返回 None。"""
    values = [float(pose[i][1]) for i in indices
              if i < pose.shape[0] and pose[i][0] > 1 and pose[i][1] > 1]
    return float(np.median(values)) if values else None


def _compute_hem_y(pose, hem_ratio, coverage):
    """计算 512 坐标系下的下摆 y；无法计算时返回 None。

    upper: 肩→髋；thigh: 肩→膝（允许覆盖大腿）；full/lower 不裁剪。
    """
    shoulder = _visible_median_y(pose, (2, 5))
    if shoulder is None:
        return None

    ratio = float(min(HEM_RATIO_MAX, max(HEM_RATIO_MIN, hem_ratio)))
    if coverage == COVERAGE_THIGH:
        knee = _visible_median_y(pose, (9, 12))
        if knee is not None and knee > shoulder:
            return int(round(shoulder + (knee - shoulder) * ratio))

    hip = _visible_median_y(pose, (8, 11))
    if hip is not None and hip > shoulder:
        return int(round(shoulder + (hip - shoulder) * ratio))
    return None


def _restrict_upper_body_mask(mask, model_parse: Image.Image, keypoint: dict,
                              width, height, hem_ratio=HEM_RATIO_DEFAULT,
                              coverage=COVERAGE_UPPER,
                              full_coverage=UPPER_FULL_COVERAGE):
    """收紧上装/长外套的重绘边界。

    upper + full_coverage=True（默认）：不做下摆截断，重绘区覆盖整件原上衣，
        结果中不会残留旧衣服（罗纹下摆/袖口等）；
    upper + full_coverage=False：下摆参考肩→髋，按 hem_ratio 水平截断（旧行为，
        截断线以下的原上衣会残留）；
    thigh: 下摆参考肩→膝，允许覆盖大腿，切点以上的裤子/裙子可参与重绘；
    full/lower 不调用本函数。
    """
    out = np.array(mask).copy()
    if out.ndim == 3:
        out = out[..., 0]

    parse_arr = np.array(model_parse.resize((width, height), Image.NEAREST))
    if parse_arr.ndim == 3:
        parse_arr = parse_arr[..., 0]

    # 腿、鞋、包、头部、背景始终保护；裤/裙是否保护由遮盖范围决定。
    protected_labels = {
        label_map["left_leg"], label_map["right_leg"],
        label_map["left_shoe"], label_map["right_shoe"],
        label_map["bag"], label_map["hat"],
        label_map["sunglasses"], label_map["head"],
        label_map["hair"],
    }
    if coverage != COVERAGE_THIGH:
        protected_labels.add(label_map["skirt"])
        protected_labels.add(label_map["pants"])
    protected = np.isin(parse_arr, tuple(protected_labels))
    out[protected] = 0

    # 常规上装默认覆盖整件原上衣，不做下摆截断：
    #   parse 出的上衣区域本身止于原衣服下沿，手臂重绘区止于腕点，
    #   因此不截断也不会侵入裤子/背景（裤子/裙/腿/鞋已在上面保护）。
    #   长外套（thigh）仍按 hem_ratio 在肩→膝之间截断，由第二阶段延伸下摆。
    if coverage == COVERAGE_UPPER and full_coverage:
        return Image.fromarray(out.astype(np.uint8))

    pose = np.array(keypoint["pose_keypoints_2d"], dtype=np.float32).reshape((-1, 2))
    hem_y = _compute_hem_y(pose, hem_ratio, coverage)
    if hem_y is not None:
        out[hem_y:, :] = 0

    return Image.fromarray(out.astype(np.uint8))


def extend_arm_mask(wrist, elbow, scale):
  wrist = elbow + scale * (wrist - elbow)
  return wrist


def hole_fill(img):
    img = np.pad(img[1:-1, 1:-1], pad_width = 1, mode = 'constant', constant_values=0)
    img_copy = img.copy()
    mask = np.zeros((img.shape[0] + 2, img.shape[1] + 2), dtype=np.uint8)

    cv2.floodFill(img, mask, (0, 0), 255)
    img_inverse = cv2.bitwise_not(img)
    dst = cv2.bitwise_or(img_copy, img_inverse)
    return dst


def refine_mask(mask):
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8),
                                           cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_L1)
    area = []
    for j in range(len(contours)):
        a_d = cv2.contourArea(contours[j], True)
        area.append(abs(a_d))
    refine_mask = np.zeros_like(mask).astype(np.uint8)
    if len(area) != 0:
        i = area.index(max(area))
        cv2.drawContours(refine_mask, contours, i, color=255, thickness=-1)

    return refine_mask


def get_mask_location(model_type, category, model_parse: Image.Image, keypoint: dict,
                      width=384, height=512, arm_width=None,
                      hem_ratio=HEM_RATIO_DEFAULT, coverage=COVERAGE_UPPER,
                      full_coverage=UPPER_FULL_COVERAGE):
    im_parse = model_parse.resize((width, height), Image.NEAREST)
    parse_array = np.array(im_parse)

    if model_type not in ('hd', 'dc'):
        raise ValueError("model_type must be 'hd' or 'dc'")

    parse_head = (parse_array == 1).astype(np.float32) + \
                 (parse_array == 3).astype(np.float32) + \
                 (parse_array == 11).astype(np.float32)

    parser_mask_fixed = (parse_array == label_map["left_shoe"]).astype(np.float32) + \
                        (parse_array == label_map["right_shoe"]).astype(np.float32) + \
                        (parse_array == label_map["hat"]).astype(np.float32) + \
                        (parse_array == label_map["sunglasses"]).astype(np.float32) + \
                        (parse_array == label_map["bag"]).astype(np.float32)

    parser_mask_changeable = (parse_array == label_map["background"]).astype(np.float32)

    arms_left = (parse_array == 14).astype(np.float32)
    arms_right = (parse_array == 15).astype(np.float32)
    arms = arms_left + arms_right

    if category == 'dresses':
        parse_mask = (parse_array == 7).astype(np.float32) + \
                     (parse_array == 4).astype(np.float32) + \
                     (parse_array == 5).astype(np.float32) + \
                     (parse_array == 6).astype(np.float32)

        parser_mask_changeable += np.logical_and(parse_array, np.logical_not(parser_mask_fixed))

    elif category == 'upper_body':
        parse_mask = (parse_array == 4).astype(np.float32) + (parse_array == 7).astype(np.float32)
        lower_cloth = np.logical_or(parse_array == label_map["skirt"],
                                    parse_array == label_map["pants"])
        if coverage == COVERAGE_THIGH:
            # 长外套：裤/裙并入可重绘区域，最终由 hem_y 截断；
            # 切点以下仍保留原裤装，避免外套无限向下延伸。
            parse_mask = np.logical_or(parse_mask > 0, lower_cloth).astype(np.float32)
            # 长外套袖子更宽：把解析出的手臂区域也纳入重绘，避免原内搭袖子残留。
            parse_mask = np.logical_or(
                parse_mask > 0, np.logical_or(arms_left > 0, arms_right > 0)
            ).astype(np.float32)
        else:
            parser_mask_fixed += lower_cloth.astype(np.float32)
        parser_mask_changeable += np.logical_and(parse_array, np.logical_not(parser_mask_fixed))
    elif category == 'lower_body':
        parse_mask = (parse_array == 6).astype(np.float32) + \
                     (parse_array == 12).astype(np.float32) + \
                     (parse_array == 13).astype(np.float32) + \
                     (parse_array == 5).astype(np.float32)
        parser_mask_fixed += (parse_array == label_map["upper_clothes"]).astype(np.float32) + \
                             (parse_array == 14).astype(np.float32) + \
                             (parse_array == 15).astype(np.float32)
        parser_mask_changeable += np.logical_and(parse_array, np.logical_not(parser_mask_fixed))
    else:
        raise NotImplementedError

    if not isinstance(keypoint, dict) or "pose_keypoints_2d" not in keypoint:
        raise ValueError("未检测到人体关键点，请上传清晰的全身人像")
    pose_data = keypoint["pose_keypoints_2d"]
    try:
        pose_data = np.array(pose_data).reshape((-1, 2))
    except (ValueError, TypeError):
        raise ValueError("人体关键点数据异常，请上传清晰的全身人像")

    if pose_data.shape[0] < 8 or pose_data.shape[1] < 2:
        raise ValueError(
            f"人体关键点数量不足（检测到 {pose_data.shape[0]} 个，至少需 8 个），请上传清晰的全身人像"
        )

    # 手臂线宽：未显式传入时按双肩距离自适应；关键点缺失则回退固定值。
    if arm_width is None:
        arm_width = _adaptive_arm_width(model_type, pose_data, coverage)
    else:
        arm_width = int(arm_width)

    im_arms_left = Image.new('L', (width, height))
    im_arms_right = Image.new('L', (width, height))
    arms_draw_left = ImageDraw.Draw(im_arms_left)
    arms_draw_right = ImageDraw.Draw(im_arms_right)
    if category == 'dresses' or category == 'upper_body':
        shoulder_right = np.multiply(tuple(pose_data[2][:2]), height / 512.0)
        shoulder_left = np.multiply(tuple(pose_data[5][:2]), height / 512.0)
        elbow_right = np.multiply(tuple(pose_data[3][:2]), height / 512.0)
        elbow_left = np.multiply(tuple(pose_data[6][:2]), height / 512.0)
        wrist_right = np.multiply(tuple(pose_data[4][:2]), height / 512.0)
        wrist_left = np.multiply(tuple(pose_data[7][:2]), height / 512.0)
        ARM_LINE_WIDTH = int(arm_width / 512 * height)
        size_left = [shoulder_left[0] - ARM_LINE_WIDTH // 2, shoulder_left[1] - ARM_LINE_WIDTH // 2, shoulder_left[0] + ARM_LINE_WIDTH // 2, shoulder_left[1] + ARM_LINE_WIDTH // 2]
        size_right = [shoulder_right[0] - ARM_LINE_WIDTH // 2, shoulder_right[1] - ARM_LINE_WIDTH // 2, shoulder_right[0] + ARM_LINE_WIDTH // 2,
                      shoulder_right[1] + ARM_LINE_WIDTH // 2]

        if wrist_right[0] <= 1. and wrist_right[1] <= 1.:
            im_arms_right = arms_right
        else:
            # 延展系数 1.0：手臂线止于腕点，避免把手掌也划入重绘区（与手部保护冲突）
            wrist_right = extend_arm_mask(wrist_right, elbow_right, 1.0)
            arms_draw_right.line(np.concatenate((shoulder_right, elbow_right, wrist_right)).astype(np.uint16).tolist(), 'white', ARM_LINE_WIDTH, 'curve')
            arms_draw_right.arc(size_right, 0, 360, 'white', ARM_LINE_WIDTH // 2)

        if wrist_left[0] <= 1. and wrist_left[1] <= 1.:
            im_arms_left = arms_left
        else:
            wrist_left = extend_arm_mask(wrist_left, elbow_left, 1.0)
            arms_draw_left.line(np.concatenate((wrist_left, elbow_left, shoulder_left)).astype(np.uint16).tolist(), 'white', ARM_LINE_WIDTH, 'curve')
            arms_draw_left.arc(size_left, 0, 360, 'white', ARM_LINE_WIDTH // 2)

        hands_left = np.logical_and(np.logical_not(im_arms_left), arms_left)
        hands_right = np.logical_and(np.logical_not(im_arms_right), arms_right)
        parser_mask_fixed += hands_left + hands_right

    parser_mask_fixed = np.logical_or(parser_mask_fixed, parse_head)
    parse_mask = cv2.dilate(parse_mask, np.ones((5, 5), np.uint16), iterations=5)
    if category == 'dresses' or category == 'upper_body':
        neck_mask = (parse_array == 18).astype(np.float32)
        neck_mask = cv2.dilate(neck_mask, np.ones((5, 5), np.uint16), iterations=1)
        neck_mask = np.logical_and(neck_mask, np.logical_not(parse_head))
        parse_mask = np.logical_or(parse_mask, neck_mask)
        arm_mask = cv2.dilate(np.logical_or(im_arms_left, im_arms_right).astype('float32'), np.ones((5, 5), np.uint16), iterations=4)
        parse_mask += np.logical_or(parse_mask, arm_mask)

    parse_mask = np.logical_and(parser_mask_changeable, np.logical_not(parse_mask))

    parse_mask_total = np.logical_or(parse_mask, parser_mask_fixed)
    inpaint_mask = 1 - parse_mask_total
    img = np.where(inpaint_mask, 255, 0)
    dst = hole_fill(img.astype(np.uint8))
    dst = refine_mask(dst)
    inpaint_mask = dst / 255 * 1
    mask = Image.fromarray(inpaint_mask.astype(np.uint8) * 255)
    mask_gray = Image.fromarray(inpaint_mask.astype(np.uint8) * 127)

    if category == 'upper_body':
        mask = _restrict_upper_body_mask(mask, im_parse, keypoint, width, height,
                                         hem_ratio=hem_ratio, coverage=coverage,
                                         full_coverage=full_coverage)
        mask_gray = Image.eval(mask, lambda v: v // 2)

    return mask, mask_gray
