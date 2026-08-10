from __future__ import annotations

from dataclasses import dataclass
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .backtest_runner import BacktestArtifact
from .openai_gateway import OpenAIGateway, compact_json
from .strategy_generator import StrategyDraft


ALLOWED_METRICS = {
    "total_return_pct", "max_drawdown_pct", "total_trades", "win_rate_pct",
    "sharpe", "final_equity",
}
TOKEN_RE = re.compile(r"\{\{([a-z_]+)\}\}")
PERCENT_RE = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?%")


@dataclass(frozen=True)
class Slide:
    eyebrow: str
    title: str
    body: str
    metric: str | None = None
    metric_label: str = ""


@dataclass(frozen=True)
class CarouselPlan:
    caption: str
    slides: tuple[Slide, ...]


def create_carousel_plan(
    gateway: OpenAIGateway,
    *,
    draft: StrategyDraft,
    artifact: BacktestArtifact,
    images: list[Path],
) -> CarouselPlan:
    instructions = """
You are the editorial designer for PocketQuant. You receive an exact historical
backtest record and two screenshots. Create an unusually clear four-slide
Instagram carousel. Return one JSON object only: {"caption":"...","slides":[
{"eyebrow":"...","title":"...","body":"...","metric":null or one allowed
metric key,"metric_label":"..."}, ... exactly four]}. Use plain, energetic
language, but never predict returns, recommend a trade, hide a weak result, or
imply that historical performance is real execution. Say historical simulation
or backtest naturally. Do not type any result number into prose. A slide may
select exactly one metric key and the renderer will insert its verified value.
Write like a sharp human creator, not a compliance memo or research paper. Use
short conversational sentences. Avoid phrases such as causal hypothesis,
deterministic engine, risk-adjusted evidence, methodology, and statistical
audit. Make the idea understandable to someone who has never coded.
The caption must contain no numbers except the strategy's indicator parameters;
end it with: Past performance does not guarantee future results.
""".strip()
    prompt = f"""
Strategy title: {draft.title}
Strategy idea: {draft.thesis}
Complexity: {draft.complexity}
LiteScript:
{draft.litescript}

Verified backtest metrics:
{compact_json(artifact.metrics)}

Allowed metric keys: {sorted(ALLOWED_METRICS)}
Slide purpose: 1 hook and exact hypothesis; 2 readable rules; 3 verified result;
4 honest interpretation and invitation to test the idea in PocketQuant.
""".strip()
    value = gateway.json_response(
        instructions=instructions,
        prompt=prompt,
        image_paths=images,
        reasoning_effort="high",
    )
    raw_slides = value.get("slides")
    if not isinstance(raw_slides, list) or len(raw_slides) != 4:
        raise ValueError("Carousel response must contain exactly four slides.")
    strategy_percentages = {
        token.replace(",", ".").lstrip("+")
        for token in PERCENT_RE.findall(draft.litescript)
    }
    slides = []
    for raw in raw_slides:
        if not isinstance(raw, dict):
            raise ValueError("Every slide must be an object.")
        metric = raw.get("metric") or None
        if metric not in ALLOWED_METRICS | {None}:
            raise ValueError(f"Unknown slide metric: {metric}")
        slide = Slide(
            eyebrow=str(raw.get("eyebrow", "")).strip()[:42],
            title=str(raw.get("title", "")).strip()[:88],
            body=str(raw.get("body", "")).strip()[:360],
            metric=metric,
            metric_label=str(raw.get("metric_label", "")).strip()[:38],
        )
        if not slide.title or not slide.body:
            raise ValueError("Every slide needs a title and body.")
        body_percentages = {
            token.replace(",", ".").lstrip("+")
            for token in PERCENT_RE.findall(slide.body)
        }
        if not body_percentages.issubset(strategy_percentages):
            raise ValueError(
                "The model placed a percentage in slide prose that is neither a "
                "verified metric token nor a literal strategy parameter."
            )
        slides.append(slide)
    caption = str(value.get("caption", "")).strip()
    if not caption:
        raise ValueError("Carousel response omitted its caption.")
    return CarouselPlan(caption=caption, slides=tuple(slides))


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: Any, width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        current = ""
        for word in paragraph.split():
            trial = f"{current} {word}".strip()
            if draw.textbbox((0, 0), trial, font=font)[2] <= width:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
    return lines


def _metric_text(key: str, metrics: dict[str, Any]) -> str:
    value = metrics[key]
    if value is None:
        return "n/a"
    if key in {"total_return_pct", "max_drawdown_pct", "win_rate_pct"}:
        return f"{float(value):+.2f}%" if key != "win_rate_pct" else f"{float(value):.1f}%"
    if key == "final_equity":
        return f"{float(value):,.0f}"
    if key == "sharpe":
        return f"{float(value):.2f}"
    return str(int(value))


def _metric_color(key: str, metrics: dict[str, Any]) -> str:
    value = metrics.get(key)
    if key in {"max_drawdown_pct"}:
        return RED
    if key in {"total_return_pct", "sharpe"} and value is not None:
        return CYAN if float(value) >= 0 else RED
    return CYAN


def render_carousel(
    plan: CarouselPlan,
    *,
    metrics: dict[str, Any],
    source_images: list[Path],
    out_dir: Path,
    strategy_title: str = "PocketQuant daily backtest",
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx, slide in enumerate(plan.slides, start=1):
        image = _background(idx)
        if idx == 1:
            _render_hook(image, slide, metrics, strategy_title)
        elif idx == 2:
            _render_rules(image, slide, source_images[-1] if source_images else None)
        elif idx == 3:
            _render_results(image, slide, metrics, source_images[0] if source_images else None)
        else:
            _render_close(image, slide, metrics)
        _header(image, idx)
        ImageDraw.Draw(image).text(
            (72, 1292),
            "HISTORICAL SIMULATION  ·  PAST PERFORMANCE ≠ FUTURE RESULTS",
            font=_font(18, bold=True),
            fill="#76809a",
        )
        path = out_dir / f"slide_{idx}.png"
        image.save(path, optimize=True, quality=95)
        paths.append(path)
    return paths


W, H = 1080, 1350
NAVY = "#080d1c"
PANEL = "#11182b"
WHITE = "#f7f9ff"
SOFT = "#aab3c7"
ACCENT = "#5d72ff"
CYAN = "#29dcc4"
AMBER = "#ffbd59"
RED = "#ff6676"


def _background(index: int) -> Image.Image:
    image = Image.new("RGB", (W, H), NAVY)
    draw = ImageDraw.Draw(image)
    top = (9, 15, 34)
    bottom = (5, 8, 18)
    for y in range(H):
        ratio = y / (H - 1)
        color = tuple(int(a + (b - a) * ratio) for a, b in zip(top, bottom))
        draw.line((0, y, W, y), fill=color)
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    glow_color = (68, 87, 255, 115) if index != 4 else (41, 220, 196, 85)
    gd.ellipse((650, -180, 1260, 430), fill=glow_color)
    gd.ellipse((-280, 900, 350, 1530), fill=(36, 76, 180, 58))
    glow = glow.filter(ImageFilter.GaussianBlur(95))
    return Image.alpha_composite(image.convert("RGBA"), glow).convert("RGB")


def _header(image: Image.Image, index: int) -> None:
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((64, 54, 274, 102), radius=24, fill="#17213c")
    draw.ellipse((78, 69, 96, 87), fill=CYAN)
    draw.text((108, 65), "POCKETQUANT", font=_font(20, bold=True), fill=WHITE)
    draw.text((940, 65), f"0{index}", font=_font(22, bold=True), fill="#7e89a3")


def _text_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    xy: tuple[int, int],
    width: int,
    size: int,
    fill: str,
    bold: bool = False,
    spacing: int = 12,
    max_lines: int | None = None,
) -> int:
    font = _font(size, bold=bold)
    lines = _wrap(draw, text, font, width)
    if max_lines is not None:
        lines = lines[:max_lines]
    x, y = xy
    line_height = size + spacing
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        y += line_height
    return y


def _metric_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    label: str,
    value: str,
    color: str = WHITE,
) -> None:
    draw.rounded_rectangle(box, radius=24, fill=PANEL, outline="#25304a", width=2)
    x1, y1, _, _ = box
    draw.text((x1 + 24, y1 + 20), label.upper(), font=_font(17, bold=True), fill="#7f8aa5")
    draw.text((x1 + 24, y1 + 54), value, font=_font(37, bold=True), fill=color)


def _render_hook(
    image: Image.Image,
    slide: Slide,
    metrics: dict[str, Any],
    strategy_title: str,
) -> None:
    draw = ImageDraw.Draw(image)
    draw.text((70, 160), "TODAY'S BACKTEST", font=_font(23, bold=True), fill=CYAN)
    y = _text_lines(
        draw,
        slide.title,
        xy=(70, 215),
        width=900,
        size=76,
        fill=WHITE,
        bold=True,
        spacing=8,
        max_lines=3,
    )
    y += 30
    _text_lines(draw, slide.body, xy=(74, y), width=850, size=31, fill=SOFT, spacing=14, max_lines=4)

    # A sharp visual anchor that makes the first slide recognizable in-feed.
    draw.text((710, 650), "PQ", font=_font(250, bold=True), fill="#151f42")
    draw.line((72, 710, 635, 710), fill=ACCENT, width=8)
    draw.text((72, 748), strategy_title.upper()[:54], font=_font(24, bold=True), fill="#cdd4e6")

    _metric_card(
        draw,
        (70, 940, 365, 1075),
        label="Return",
        value=_metric_text("total_return_pct", metrics),
        color=_metric_color("total_return_pct", metrics),
    )
    _metric_card(
        draw, (392, 940, 687, 1075), label="Trades", value=_metric_text("total_trades", metrics)
    )
    _metric_card(
        draw, (714, 940, 1009, 1075), label="Drawdown", value=_metric_text("max_drawdown_pct", metrics), color=RED
    )
    draw.rounded_rectangle((70, 1110, 1009, 1235), radius=26, fill="#5d72ff")
    draw.text((102, 1137), "ONE IDEA  →  EXACT RULES  →  ONE REPRODUCIBLE RESULT", font=_font(25, bold=True), fill=WHITE)


def _chart_card(image: Image.Image, source_path: Path | None, box: tuple[int, int, int, int]) -> None:
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(box, radius=30, fill="#f7f9ff", outline="#2a3552", width=2)
    if source_path is None:
        return
    source = Image.open(source_path).convert("RGB")
    x1, y1, x2, y2 = box
    fitted = ImageOps.contain(source, (x2 - x1 - 32, y2 - y1 - 32))
    image.paste(fitted, (x1 + (x2 - x1 - fitted.width) // 2, y1 + (y2 - y1 - fitted.height) // 2))


def _render_rules(image: Image.Image, slide: Slide, chart_path: Path | None) -> None:
    draw = ImageDraw.Draw(image)
    draw.text((70, 154), "THE RULES", font=_font(23, bold=True), fill=AMBER)
    _text_lines(draw, slide.title, xy=(70, 202), width=900, size=62, fill=WHITE, bold=True, spacing=8, max_lines=2)
    _chart_card(image, chart_path, (70, 390, 1010, 935))
    draw.rounded_rectangle((70, 970, 1010, 1235), radius=28, fill=PANEL, outline="#27324c", width=2)
    draw.ellipse((101, 1010, 131, 1040), fill=AMBER)
    _text_lines(draw, slide.body, xy=(154, 1004), width=810, size=29, fill="#dbe1ef", spacing=13, max_lines=5)


def _render_results(
    image: Image.Image,
    slide: Slide,
    metrics: dict[str, Any],
    equity_path: Path | None,
) -> None:
    draw = ImageDraw.Draw(image)
    draw.text((70, 154), "VERIFIED RESULT", font=_font(23, bold=True), fill=CYAN)
    _text_lines(draw, slide.title, xy=(70, 202), width=900, size=58, fill=WHITE, bold=True, spacing=8, max_lines=2)
    draw.text(
        (70, 350),
        _metric_text("total_return_pct", metrics),
        font=_font(112, bold=True),
        fill=_metric_color("total_return_pct", metrics),
    )
    draw.text((75, 470), "HISTORICAL TOTAL RETURN", font=_font(20, bold=True), fill="#7f8aa5")
    _metric_card(draw, (600, 336, 790, 475), label="Trades", value=_metric_text("total_trades", metrics))
    _metric_card(draw, (815, 336, 1010, 475), label="Win rate", value=_metric_text("win_rate_pct", metrics), color=AMBER)
    _chart_card(image, equity_path, (70, 535, 1010, 1005))
    _text_lines(draw, slide.body, xy=(72, 1045), width=920, size=27, fill=SOFT, spacing=12, max_lines=4)


def _render_close(image: Image.Image, slide: Slide, metrics: dict[str, Any]) -> None:
    draw = ImageDraw.Draw(image)
    draw.text((70, 154), "THE HONEST READ", font=_font(23, bold=True), fill=AMBER)
    y = _text_lines(draw, slide.title, xy=(70, 210), width=900, size=72, fill=WHITE, bold=True, spacing=10, max_lines=3)
    y += 30
    if slide.metric:
        draw.rounded_rectangle((70, y, 455, y + 155), radius=28, fill=PANEL, outline="#2d3957", width=2)
        draw.text(
            (98, y + 24),
            _metric_text(slide.metric, metrics),
            font=_font(58, bold=True),
            fill=_metric_color(slide.metric, metrics),
        )
        draw.text((100, y + 101), (slide.metric_label or slide.metric).upper(), font=_font(17, bold=True), fill="#7f8aa5")
        y += 205
    y = _text_lines(draw, slide.body, xy=(74, y), width=860, size=34, fill="#dce2f0", spacing=17, max_lines=6)
    cta_y = max(925, y + 65)
    draw.rounded_rectangle((70, cta_y, 1010, cta_y + 205), radius=34, fill=ACCENT)
    draw.text((108, cta_y + 35), "WHAT WOULD YOU CHANGE?", font=_font(30, bold=True), fill="#dbe1ff")
    draw.text((108, cta_y + 85), "Describe it. Backtest it. Inspect every rule.", font=_font(36, bold=True), fill=WHITE)
    draw.text((108, cta_y + 145), "POCKETQUANT", font=_font(21, bold=True), fill="#cbd3ff")
