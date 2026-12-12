"""NeuroRSA 架構圖（流程版，PIL 手繪、可重繪）。

排版原則：四層由上而下，層與層之間的間距＝**資料流通道**，
通道裡畫下行箭頭（實測檔案名）與上行箭頭（回饋），底部是紅線與頁腳。
改內容只動 DATA BLOCK，跑 `python render_flow.py architecture.png` 重繪。
沿用 cjk-table-image 的地雷規避：逐字字型 fallback、token 感知斷行、
兩輪算高度、長邊 <2048 px、畫前先做缺字檢查。
"""
from __future__ import annotations

import os
import sys

from PIL import Image, ImageDraw, ImageFont

FONT_CHAIN = [p for p in ("C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/mingliu.ttc")
              if os.path.exists(p)]
if not FONT_CHAIN:
    raise SystemExit("找不到 CJK 字型")

W = 1660
PAD_X = 28
CARD_GAP = 16
GAP = 74          # 資料流通道高度
CHIP_H = 26

SIZES = {"title": 40, "sub": 21, "band": 25, "card": 23, "body": 19, "foot": 18, "note": 17}
LINE_H = {"title": 50, "sub": 30, "band": 32, "card": 29, "body": 25, "foot": 24, "note": 23}

INK = (21, 38, 53)
MUTED = (84, 103, 122)
BORDER = (206, 216, 226)
BG = (243, 245, 248)
ACCENT = (14, 116, 109)
AMBER = (176, 108, 20)
BAND_FILL = (255, 255, 255)
CARD_FILL = (247, 249, 251)
KEY = (255, 243, 214)
CHIP_FILL = (255, 255, 255)

# ============ DATA BLOCK ============
TITLE = "NeuroRSA 軟體架構與資料流"
SUBTITLE = ("四層由上而下；層與層之間的通道＝實際在傳的檔案（無 DB、無 queue）\n"
            "下行箭頭＝產物流動，上行箭頭＝回饋控制｜行數與檔名皆為 2026-12-11 實測")

BANDS = [
    ("① 模型與資料核心（neurorsa/）", [
        ("model.py 366 行", "模型本體：Standard、Looped Transformer\nMLP Mixer、ModelConfig"),
        ("arithmetic・domain・encoding", "四則資料族 add、sub、mul、div\n質數因數域、二進位編碼、QAT"),
        ("artifact・data・dataset_store", ".nrsa 套件（SHA-256 與 shape 驗證）\n資料載入、封存、跨 split 重疊檢查"),
    ], 3),
    ("② 訓練與課程", [
        ("training.py 770 行", "單容量訓練：多卡與 CPU 混合、OOM 接手\nCheckpoint、控制檔、環境快照"),
        ("curriculum.py 733 行", "一模型一 optimizer\n最終提交前不落盤權重（閘門）"),
        ("model_growth.py 509 行", "Net2Net 複製、寬度／FFN／attention 變形\nMoE 專家、identity 區塊"),
        ("runtime・benchmark・diagnostics", "決定性演算與裝置解析（CUDA 雙序號地雷）\nWilson CI、梯度分層、單批擬合探測"),
    ], 3),
    ("③ 自適應研究：三層要分清楚", [
        ("train --sampling adaptive", "定期驗證後提高退步任務的抽樣比例\n比例進 Checkpoint，續訓沿用"),
        ("adaptive.py 1,005 行（V0.1）", "閉環 plan→diagnose→decide→advance\n只寫事件與報告，不落盤權重、不會變強"),
        ("adaptive_v1.py 1,490 行（V1.0）", "分支→評選 incumbent→退步回滾→每輪存檔\n--resume 接續同一 run；rounds=null 無限輪"),
        ("tools/autoresearch.py＋core 14 模組", "提案→600 秒 trial→primary 評分→閘門 A/B→升格\n帳本 19 欄；失敗 trial 一律留檔"),
        ("tools/diagnostic_kb.py（175 規則）", "現象→待檢驗假設→診斷實驗→處置\n含 P0 到 P6 優先序；正典與產生器分離"),
        ("tools/overfit_probe・sweep", "既有探測：單批擬合、形狀掃描\nKB 點名的診斷實驗尚未全自動化"),
    ], 3),
    ("④ 無人值守外殼（Hermes cron＋排程腳本）", [
        ("發車器 launch", "cron 每 2 小時（調參）與 45 分（進化）\n閘門全過才脫離啟動訓練"),
        ("看門狗 watch", "事件層指紋：升格／回滾／崩潰／卡住才推播\n推播附 KB 規則行"),
        ("GPU 租約 gpu.lease.json", "兩條自轉輪流用同一張空卡（torch cuda:1）\n程序死＝租約 free"),
        ("控制檔 pause／stop", "autoresearch 與 evolve-v1 各一份\nevolve 的 stop 不自動清"),
        ("Studio 8088・server.py", "工作檯與 Agent API\n訓練監控、匯出與正式推論"),
        ("autoloop_state.json・log", "發車與推播狀態、指紋存放處\n看門狗的輸入"),
    ], 3),
]

# 通道＝資料流。down 向下（產物），up 向上（回饋控制）
FLOWS = [
    {"down": ["configs/*.json 訓練組態", "dataset/dataset_v3/manifest.json 封存資料"],
     "up": ["下一輪的形狀與超參（提案落地）"]},
    {"down": ["metrics.json（loss、samples/s、峰值 VRAM）", "validation.json（逐任務 exact_match、coverage）",
              "checkpoint.pt"],
     "up": ["自適應取樣比例寫回 Checkpoint"]},
    {"down": ["registry.json（incumbent、rounds、best_dev 逐難度）", "results.tsv（primary、gate_delta、decision）",
              "live-round.json（當前輪分支與步數）"],
     "up": ["發車指令＋--resume 接續同一 registry", "KB 診斷建議→提案 prompt（僅 llm/hybrid 模式會讀）"]},
    {"down": ["Telegram 推播：只在升格／回滾／崩潰／卡住", "（未啟用）LLM :8081 提案：切 --proposer llm/hybrid 才走",
              "GPU cuda:1 租約交接（torch 序，非 nvidia-smi 序）"],
     "up": []},
]

REDLINES = ("紅線（架構的一部份，不是建議）", [
    "program.md 不得改；dataset_v3/manifest.json 與 gate_pool_v1 不動；model.py 編碼層不動",
    "evaluation/blind_eval_v1 永不進訓練：封存測驗集不可被自動搜尋反覆利用",
    "KB 的 cause 只能當假設；不得只以 Loss 停滯判定容量不足；P0（非有限數值）先於一切調參",
    "測試基準 376 passed 5 skipped：只准增加測試，不准減少、不准改成 skip",
])

FOOT = ("來源：README.md 實測行數與本輪實跑產物｜本檔由 docs/architecture/render_flow.py 產生，改 DATA BLOCK 重跑即出新圖"
        "｜已知缺口：KB 只給建議不跑實驗、ATS 四項護欄零件尚未接線、租約只在發車那一刻仲裁")
# ============ /DATA BLOCK ============


def build_chain():
    out = []
    for path in FONT_CHAIN:
        cache = {name: ImageFont.truetype(path, size, index=0) for name, size in SIZES.items()}
        out.append(cache)
    return out


CHAIN = build_chain()


def pick_font(ch, kind):
    if ch == " ":
        return CHAIN[0][kind]
    for cache in CHAIN:
        box = cache[kind].getbbox(ch)
        if box and box[2] > 1:
            return cache[kind]
    return None


def runs_of(text, kind):
    runs = []
    for ch in text:
        font = pick_font(ch, kind) or pick_font("？", kind)
        if runs and runs[-1][0] is font:
            runs[-1][1] += ch
        else:
            runs.append([font, ch])
    return runs


def text_width(text, kind):
    return sum(font.getlength(part) for font, part in runs_of(text, kind))


def tokens(text):
    out, buf = [], ""
    for ch in text:
        if ch.isascii() and not ch.isspace():
            buf += ch
        else:
            if buf:
                out.append(buf)
                buf = ""
            out.append(ch)
    if buf:
        out.append(buf)
    return out


def wrap(text, kind, max_w):
    lines = []
    for para in text.split("\n"):
        line = ""
        for tok in tokens(para):
            trial = line + tok
            if not line or text_width(trial, kind) <= max_w:
                line = trial
            else:
                lines.append(line)
                line = tok
        lines.append(line)
    return [ln for ln in lines if ln.strip() != ""]


def draw_mixed(draw, x, y, text, kind, fill):
    for font, part in runs_of(text, kind):
        draw.text((x, y), part, font=font, fill=fill)
        x += font.getlength(part)


def check_glyphs():
    text = TITLE + SUBTITLE + FOOT + REDLINES[0] + "".join(REDLINES[1])
    for title, cards, _ in BANDS:
        text += title + "".join(t + b for t, b in cards)
    for flow in FLOWS:
        text += "".join(flow["down"]) + "".join(flow["up"])
    return sorted({ch for ch in set(text) if ch.strip() and pick_font(ch, "body") is None})


def chip_rows(labels, x0, max_w, kind="note"):
    """把標籤排成數行（依實測寬度），回傳 [(y 相對, [(x, label, w), ...]), ...]。"""
    rows = []
    line = []
    cursor = 0
    for label in labels:
        w = int(text_width(label, kind)) + 22
        if line and cursor + w > max_w:
            rows.append(line)
            line, cursor = [], 0
        line.append((cursor, label, w))
        cursor += w + 10
    if line:
        rows.append(line)
    return rows


def layout():
    inner_w = W - 2 * PAD_X
    y = 24
    header_h = LINE_H["title"] + 10
    sub_lines = wrap(SUBTITLE, "sub", inner_w)
    header_h += len(sub_lines) * LINE_H["sub"]
    y += header_h + 16

    nodes = []
    for bi, (band_title, cards, cols) in enumerate(BANDS):
        card_w = (inner_w - (cols - 1) * CARD_GAP) / cols
        rows = [cards[i:i + cols] for i in range(0, len(cards), cols)]
        row_heights, wrapped = [], []
        for row in rows:
            heights, row_wrap = [], []
            for title, body in row:
                t_lines = wrap(title, "card", card_w - 30)
                b_lines = wrap(body, "body", card_w - 30)
                row_wrap.append((t_lines, b_lines))
                heights.append(12 + len(t_lines) * LINE_H["card"] + len(b_lines) * LINE_H["body"] + 12)
            row_heights.append(max(heights))
            wrapped.append(row_wrap)
        band_h = 12 + LINE_H["band"] + sum(row_heights) + (len(rows) - 1) * CARD_GAP + 12
        nodes.append({"kind": "band", "index": bi, "title": band_title, "y": y, "h": band_h,
                      "rows": row_heights, "wrapped": wrapped, "cols": cols, "card_w": card_w})
        flow = FLOWS[bi]
        chips_x = PAD_X + 250
        chip_w_max = W - PAD_X - chips_x - 8
        down = chip_rows(flow["down"], chips_x, chip_w_max)
        up = chip_rows(flow["up"], chips_x, chip_w_max)
        rows_needed = len(down) + len(up)
        gap_h = max(GAP, 12 + rows_needed * (CHIP_H + 6))
        nodes.append({"kind": "flow", "index": bi, "y": y + band_h, "h": gap_h,
                      "down": down, "up": up, "chips_x": chips_x})
        y += band_h + gap_h

    red_lines = [wrap(t, "note", inner_w - 44) for t in REDLINES[1]]
    red_h = 12 + LINE_H["band"] + sum(len(ln) for ln in red_lines) * LINE_H["note"] + 12
    nodes.append({"kind": "red", "title": REDLINES[0], "y": y, "h": red_h, "lines": red_lines})
    y += red_h + 18
    foot_lines = wrap(FOOT, "foot", inner_w)
    return nodes, {"bottom": y, "foot_lines": foot_lines, "inner_w": inner_w,
                   "header_h": header_h, "sub_lines": sub_lines}


def main():
    missing = check_glyphs()
    if missing:
        print("缺字檢查（要改措辭）:", missing)
        return 3
    print("缺字檢查：通過")

    nodes, meta = layout()
    H = int(meta["bottom"] + len(meta["foot_lines"]) * LINE_H["foot"] + 12)
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    y = 24
    draw_mixed(draw, PAD_X, y, TITLE, "title", INK)
    y += LINE_H["title"] + 10
    for line in meta["sub_lines"]:
        draw_mixed(draw, PAD_X, y, line, "sub", MUTED)
        y += LINE_H["sub"]

    for node in nodes:
        x0, y0 = PAD_X, node["y"]
        x1 = W - PAD_X
        if node["kind"] == "band":
            y1 = y0 + node["h"]
            draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=BAND_FILL, outline=BORDER, width=2)
            draw_mixed(draw, x0 + 18, y0 + 11, node["title"], "band", ACCENT)
            cy = y0 + 12 + LINE_H["band"]
            for row_h, row_wrap in zip(node["rows"], node["wrapped"]):
                cx = x0 + 14
                for t_lines, b_lines in row_wrap:
                    cw = node["card_w"]
                    key = t_lines[0].startswith("adaptive_v1") or t_lines[0].startswith("tools/diagnostic_kb")
                    draw.rounded_rectangle([cx, cy, cx + cw, cy + row_h], radius=10,
                                           fill=KEY if key else CARD_FILL, outline=BORDER, width=1)
                    ty = cy + 9
                    for line in t_lines:
                        draw_mixed(draw, cx + 15, ty, line, "card", INK)
                        ty += LINE_H["card"]
                    for line in b_lines:
                        draw_mixed(draw, cx + 15, ty, line, "body", MUTED)
                        ty += LINE_H["body"]
                    cx += cw + CARD_GAP
                cy += row_h + CARD_GAP
        elif node["kind"] == "flow":
            # 下行箭頭（產物）與上行箭頭（回饋）
            down_x = PAD_X + 92
            up_x = PAD_X + 172
            top, bot = y0 + 6, y0 + node["h"] - 6
            draw.line([down_x, top, down_x, bot], fill=ACCENT, width=4)
            draw.polygon([(down_x - 8, bot - 12), (down_x + 8, bot - 12), (down_x, bot)], fill=ACCENT)
            if node["up"]:
                draw.line([up_x, bot, up_x, top], fill=AMBER, width=4)
                draw.polygon([(up_x - 8, top + 12), (up_x + 8, top + 12), (up_x, top - 2)], fill=AMBER)
            draw_mixed(draw, PAD_X + 2, y0 + 10, "產物", "note", ACCENT)
            if node["up"]:
                draw_mixed(draw, PAD_X + 2, y0 + node["h"] - 30, "回饋", "note", AMBER)
            cy = y0 + 10
            for row in node["down"]:
                for off, label, w in row:
                    cx = node["chips_x"] + off
                    draw.rounded_rectangle([cx, cy, cx + w, cy + CHIP_H], radius=13,
                                           fill=CHIP_FILL, outline=ACCENT, width=1)
                    draw_mixed(draw, cx + 11, cy + 3, label, "note", INK)
                cy += CHIP_H + 6
            cy += 2
            for row in node["up"]:
                for off, label, w in row:
                    cx = node["chips_x"] + off
                    draw.rounded_rectangle([cx, cy, cx + w, cy + CHIP_H], radius=13,
                                           fill=(252, 246, 236), outline=AMBER, width=1)
                    draw_mixed(draw, cx + 11, cy + 3, label, "note", (122, 78, 12))
                cy += CHIP_H + 6
        else:
            y1 = y0 + node["h"]
            draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(255, 246, 224),
                                   outline=(226, 196, 130), width=2)
            draw_mixed(draw, x0 + 18, y0 + 10, node["title"], "band", (122, 78, 12))
            ty = y0 + 10 + LINE_H["band"]
            for lines in node["lines"]:
                for line in lines:
                    draw_mixed(draw, x0 + 22, ty, line, "note", (92, 60, 8))
                    ty += LINE_H["note"]

    fy = meta["bottom"] + 2
    for line in meta["foot_lines"]:
        draw_mixed(draw, PAD_X, fy, line, "foot", MUTED)
        fy += LINE_H["foot"]

    out = sys.argv[1] if len(sys.argv) > 1 else "architecture.png"
    img.save(out)
    print("SAVED", os.path.abspath(out), img.size, "最長邊", max(img.size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
