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
HASHTAG_RE = re.compile(r"(?<!\w)#[A-Za-z][A-Za-z0-9_]*")
CORE_HASHTAGS = ("#PocketQuant", "#Backtesting")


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
backtest record and two screenshots. Create a concise four-slide Instagram
carousel. Return one JSON object only: {"caption":"...","slides":[
{"eyebrow":"...","title":"...","body":"...","metric":null or one allowed
metric key,"metric_label":"..."}, ... exactly four]}.

There is no room for filler, generic praise, methodology language, or repeated
ideas. Use this exact information hierarchy:
1. STRATEGY OF THE DAY. The title is a plain-English strategy description in at
   most 12 words. The body gives only the essential entry/exit logic in one
   sentence of at most 22 words. Do not reveal the result. metric must be null.
2. RESULT. Reveal the historical result immediately. The title is one short,
   useful question about the outcome, such as "It won. Was it luck?" or "Why
   did it break in the bear market?" The renderer places this single question
   below the result. Leave body empty; do not add a second interpretation.
   metric must be total_return_pct.
3. QUICK READ. Give one concrete strength and one concrete weakness visible in
   the trade chart: refer to entries, exits, reversals, trends, or holding
   periods only when visible. Do not describe the equity curve on this slide.
   The title has at most 7 words and the body has at most 28 words. Do not
   invent a cause that the evidence cannot show. metric must be null.
4. BUILD THE NEXT VERSION. In at most 12 words, explain that PocketQuant lets
   the reader change a rule and test it quickly. Do not repeat "waitlist" or
   "link in bio" because the renderer adds that CTA. body may be empty. metric
   must be null.

Never predict returns, recommend a trade, hide a weak result, or imply that a
historical simulation is live execution. Do not type any result number into
prose; the renderer inserts verified values. The caption must be brief: one
sentence for the rules, one sentence for the historical result without adding
unverified numbers, then a waitlist invitation and the exact disclaimer:
Past performance does not guarantee future results.

After the disclaimer, add one final line containing 5 to 8 concise hashtags.
Always include #PocketQuant and #Backtesting. Choose the remaining hashtags
only from the actual assets and methods in the supplied strategy, plus neutral
research terms such as #QuantResearch or #StrategyTesting. Never use profit
promises, advice language, unrelated trending tags, or more than 8 hashtags.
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
    expected_metrics = (None, "total_return_pct", None, None)
    for index, raw in enumerate(raw_slides):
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
        if not slide.title:
            raise ValueError("Every slide needs a title.")
        if index in {0, 2} and not slide.body:
            raise ValueError(f"Slide {index + 1} needs a body.")
        if slide.metric != expected_metrics[index]:
            raise ValueError(
                f"Slide {index + 1} must use metric {expected_metrics[index]!r}."
            )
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
    caption = ensure_caption_hashtags(
        str(value.get("caption", "")).strip(),
        strategy_text=f"{draft.title}\n{draft.thesis}\n{draft.litescript}",
    )
    if not caption:
        raise ValueError("Carousel response omitted its caption.")
    return CarouselPlan(caption=caption, slides=tuple(slides))


def ensure_caption_hashtags(caption: str, *, strategy_text: str = "") -> str:
    """Return a concise caption whose final line has 5-8 relevant hashtags."""
    caption = caption.strip()
    if not caption:
        return ""

    existing = HASHTAG_RE.findall(caption)
    prose = HASHTAG_RE.sub("", caption)
    prose = re.sub(r"[ \t]+\n", "\n", prose)
    prose = re.sub(r"\n{3,}", "\n\n", prose).strip()

    candidates = [*CORE_HASHTAGS, *existing]
    source = strategy_text.lower()
    contextual = (
        ("btc", "#Bitcoin"),
        ("bitcoin", "#Bitcoin"),
        ("eth", "#Ethereum"),
        ("ethereum", "#Ethereum"),
        ("gc_f", "#Gold"),
        ("gold", "#Gold"),
        ("rsi", "#RSI"),
        ("sma", "#SMA"),
        ("ema", "#EMA"),
        ("trendline", "#Trendlines"),
    )
    candidates.extend(tag for needle, tag in contextual if needle in source)
    candidates.extend(("#QuantResearch", "#StrategyTesting", "#HistoricalSimulation"))

    tags: list[str] = []
    seen: set[str] = set()
    for tag in candidates:
        key = tag.casefold()
        if key in seen:
            continue
        seen.add(key)
        tags.append(tag)
        if len(tags) == 8:
            break

    if len(tags) < 5:
        raise ValueError("Caption hashtag normalization produced fewer than 5 tags.")
    return f"{prose}\n\n{' '.join(tags)}"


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


def _font_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    max_width: int,
    start_size: int,
    min_size: int,
    bold: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Choose the largest font that keeps a single-line value inside its box."""
    for size in range(start_size, min_size - 1, -2):
        font = _font(size, bold=bold)
        box = draw.textbbox((0, 0), text, font=font)
        if box[2] - box[0] <= max_width:
            return font
    return _font(min_size, bold=bold)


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
            _render_results(image, slide, metrics, source_images[0] if source_images else None)
        elif idx == 3:
            _render_rules(image, slide, source_images[-1] if source_images else None)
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
    draw.text((70, 160), "STRATEGY OF THE DAY", font=_font(23, bold=True), fill=CYAN)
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
    _text_lines(draw, slide.body, xy=(74, y), width=850, size=31, fill=SOFT, spacing=14, max_lines=3)

    # A sharp visual anchor that makes the first slide recognizable in-feed.
    draw.text((710, 650), "PQ", font=_font(250, bold=True), fill="#151f42")
    draw.line((72, 710, 635, 710), fill=ACCENT, width=8)
    draw.text((72, 748), "NO RESULT YET.", font=_font(24, bold=True), fill="#cdd4e6")

    draw.rounded_rectangle((70, 920, 1010, 1195), radius=34, fill=ACCENT)
    draw.text((108, 965), "GUESS THE RESULT", font=_font(47, bold=True), fill=WHITE)
    draw.text((108, 1042), "Write it in the comments", font=_font(36, bold=True), fill="#e4e8ff")
    draw.text((108, 1098), "before you swipe.", font=_font(36, bold=True), fill="#e4e8ff")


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
    draw.text((70, 154), "QUICK READ", font=_font(23, bold=True), fill=AMBER)
    _text_lines(draw, slide.title, xy=(70, 202), width=900, size=62, fill=WHITE, bold=True, spacing=8, max_lines=2)
    _chart_card(image, chart_path, (70, 390, 1010, 935))
    draw.rounded_rectangle((70, 970, 1010, 1235), radius=28, fill=PANEL, outline="#27324c", width=2)
    draw.ellipse((101, 1010, 131, 1040), fill=AMBER)
    _text_lines(draw, slide.body, xy=(154, 1004), width=810, size=31, fill="#dbe1ef", spacing=14, max_lines=3)


def _render_results(
    image: Image.Image,
    slide: Slide,
    metrics: dict[str, Any],
    equity_path: Path | None,
) -> None:
    draw = ImageDraw.Draw(image)
    draw.text((70, 154), "RESULT", font=_font(23, bold=True), fill=CYAN)
    return_text = _metric_text("total_return_pct", metrics)
    draw.text(
        (70, 210),
        return_text,
        font=_font_to_width(
            draw,
            return_text,
            max_width=490,
            start_size=112,
            min_size=76,
            bold=True,
        ),
        fill=_metric_color("total_return_pct", metrics),
    )
    draw.text((75, 330), "HISTORICAL TOTAL RETURN", font=_font(20, bold=True), fill="#7f8aa5")
    _metric_card(draw, (600, 200, 790, 339), label="Trades", value=_metric_text("total_trades", metrics))
    _metric_card(draw, (815, 200, 1010, 339), label="Win rate", value=_metric_text("win_rate_pct", metrics), color=AMBER)
    _chart_card(image, equity_path, (70, 390, 1010, 970))
    _text_lines(draw, slide.title, xy=(72, 1025), width=920, size=52, fill=WHITE, bold=True, spacing=10, max_lines=3)


def _render_close(image: Image.Image, slide: Slide, metrics: dict[str, Any]) -> None:
    draw = ImageDraw.Draw(image)
    draw.text((70, 154), "BUILD THE NEXT VERSION", font=_font(23, bold=True), fill=AMBER)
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
    y = _text_lines(draw, slide.body, xy=(74, y), width=860, size=36, fill="#dce2f0", spacing=17, max_lines=3)
    cta_y = max(925, y + 65)
    draw.rounded_rectangle((70, cta_y, 1010, cta_y + 205), radius=34, fill=ACCENT)
    draw.text((108, cta_y + 35), "JOIN THE WAITLIST", font=_font(34, bold=True), fill="#dbe1ff")
    draw.text((108, cta_y + 91), "Link in bio", font=_font(46, bold=True), fill=WHITE)
    draw.text((108, cta_y + 153), "POCKETQUANT", font=_font(21, bold=True), fill="#cbd3ff")
