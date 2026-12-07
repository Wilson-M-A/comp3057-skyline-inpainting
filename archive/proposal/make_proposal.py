#!/usr/bin/env python3
"""Build the one-page COMP3057 proposal as .docx (Times New Roman 12, single spacing, justified).

Usage (patchrec env):
  pip install python-docx
  python proposal/make_proposal.py            # writes proposal/proposal.docx
  soffice --headless --convert-to pdf --outdir proposal proposal/proposal.docx

Numbers in section 2 come from data_raw/download_info.json and pilot_out/pilot_results.json
(MEASURED). Anything about the U-Net is an EXPECTATION and is worded that way.
"""
import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

HERE = os.path.dirname(os.path.abspath(__file__))

TITLE = "Filling Covered Patches in Hong Kong Island Skyline Photos with a U-Net"

# (heading, [paragraphs]); a paragraph is a list of (text, bold) runs or a plain string
SECTIONS = [
    ("1 Research question and target", [
        "Given a skyline photograph in which one square (32 or 64 pixels) has been covered, "
        "can a small convolutional network reconstruct the covered pixels more accurately than neighbouring-pixel "
        "interpolation? Output: the 256×256 RGB photograph with only the covered square replaced.",
    ]),
    ("2 Data and pilot check", [
        "Data: Wikimedia Commons category Hong Kong skylines (Hong Kong Island), "
        "https://commons.wikimedia.org/wiki/Category:Hong_Kong_skylines_(Hong_Kong_Island), main category only, "
        "all 278 files downloaded via the Commons API on 23 October 2026 (all CC, CC0 or public domain; authors "
        "recorded). Measured: 0 exact duplicates, 4 wide panoramas; a visual check found 88 near-identical photos in "
        "13 burst series and 39 files whose main subject is a person, ship, road or pier. Pilot: 30 images (one per "
        "filename group, at most 3 per author) at 256×256, 5 random squares per image and size. Masked MAE (0–255 "
        "scale): mean-colour fill 47.8 (32 px) and 47.1 (64 px); OpenCV Telea inpainting 14.1 ± 6.3 (32 px) and "
        "18.3 ± 7.0 (64 px), ± = std across images. The pilot showed that Telea is plausible on sky and water but smears building edges and "
        "night lights. Expected, not measured: the U-Net's advantage should be larger on 64 px squares (masked MAE "
        "below Telea's 18.3), since it can learn edges and repeated textures; on 32 px squares it may only match "
        "Telea's 14.1, as most covered pixels are near the border. The experiments will test this.",
    ]),
    ("3 Basic functionality and neural model", [
        "(1) Group photographs (filename series, near-duplicates, visual similarity) with union-find and split whole "
        "groups into training, validation and test (about 70/15/15) before making masked copies; masks of 32 and "
        "64 px at random locations. (2) Train a network on the masked RGB image plus a binary mask; output = mask × "
        "prediction + (1 − mask) × input, so observed pixels are kept; L1 loss on the square. (3) A demo that takes a "
        "new photograph and a user-chosen square and returns the masked input and reconstruction. (4) Compare with "
        "simple fills using fixed test masks; report masked MAE/MSE separately for each mask size and show "
        "successful and failed reconstructions. Network: a small "
        "U-Net (four levels, a few million parameters) trained from scratch; it suits our data (about 280 images, too "
        "few for a large GAN) and computing resources (an Apple M3 Pro laptop GPU).",
    ]),
    ("4 Two custom innovation modules", [
        [("Module 1  Edge-guided reconstruction ", True),
         ("(adapted from EdgeConnect, Nazeri et al., 2019). Problem: an L1-trained U-Net blurs the square and "
          "loses building outlines. Input: masked greyscale image, the mask, and Canny "
          "edges of the masked image with the square's own border edges removed; full-image edges serve only as "
          "training targets. Output: a predicted edge map inside the square, fed to the U-Net as a fifth input "
          "channel. Build: a small edge CNN trained on the training split only with binary cross-entropy, then "
          "frozen. Evaluation: masked MAE/MSE, SSIM and edge F1 inside the square.", False)],
        [("Module 2  Contextual-attention layer ", True),
         ("(simplified from Yu et al., 2018). Problem: a plain U-Net has no explicit way to copy similar texture from "
          "far away, yet skylines repeat windows and floors. Input: the 64×64 decoder feature map (the 16×16 "
          "bottleneck is too coarse) and the mask. Output: covered-position features "
          "replaced by a softmax-weighted sum (cosine similarity) of features at observed positions only, fused by a "
          "1×1 convolution. Evaluation: masked MAE/MSE per mask size and on building-dense squares.", False)],
    ]),
    ("5 Baseline and evaluation", [
        "Simple non-learning baselines: OpenCV Telea inpainting, and mean-colour fill as a floor. Validation and test (about 15% each) are whole groups of skyline photos, "
        "held out before masking. The 88 burst-series photos stay in training, so no near-copy leaks into the test "
        "set and no series dominates it; the 4 panoramas and 39 non-skyline files also stay in training, as they "
        "should still teach edges and textures. Fixed-seed test masks are "
        "shared by every method; the test set is not used for tuning. Metrics: "
        "masked MAE and MSE per mask size, plus PSNR/SSIM. Experiments: basic only, basic + Module 1, "
        "basic + Module 2 and basic + both, 3 seeds each (mean ± std), same test masks.",
    ]),
    ("6 AI use and evidence of your work", [
        "I used Claude (Anthropic) to discuss the topic, write the download and pilot scripts and draft this text, "
        "and ChatGPT (OpenAI) to review the draft. I ran the scripts, checked every measured number and image, and "
        "can provide the conversation records.",
    ]),
]


def set_font(run, size=12, bold=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")


def para(doc, runs, space_before=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing = 1.0
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(0)
    if isinstance(runs, str):
        runs = [(runs, False)]
    for text, bold in runs:
        set_font(p.add_run(text), bold=bold)
    return p


def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)        # A4
    sec.left_margin = sec.right_margin = Cm(1.9)
    sec.top_margin = sec.bottom_margin = Cm(1.6)

    para(doc, [("Project title  ", True), (TITLE, False)])
    for heading, paras in SECTIONS:
        para(doc, [(heading, True)], space_before=3)
        for p in paras:
            para(doc, p)

    out = os.path.join(HERE, "proposal.docx")
    doc.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
