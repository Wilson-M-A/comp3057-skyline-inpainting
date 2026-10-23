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
        "recorded). Measured: 0 exact duplicates, 40 files with a near-duplicate, 4 wide panoramas; 86 files (31%) "
        "come from two uploader names with matching frame numbers and views, i.e. one hotel-window source; a visual "
        "check flagged 39 files whose main subject is a person, ship, road or pier. Pilot: 30 images (one per "
        "filename group, at most 3 per author) at 256×256, 5 random squares per image and size. Masked MAE (0–255 "
        "scale): mean-colour fill 47.8 (32 px) and 47.1 (64 px); OpenCV Telea inpainting 14.1 ± 6.3 (32 px) and "
        "18.3 ± 7.0 (64 px). The pilot showed that Telea is plausible on sky and water but smears building edges and "
        "night lights. Expected, not measured: the U-Net should beat Telea on 64 px squares (masked MAE about 15) "
        "but may only match it on 32 px squares.",
    ]),
    ("3 Basic functionality and neural model", [
        "(1) Group photographs (filename series, near-duplicates, the hotel source) with union-find and split whole "
        "groups into training, validation and test (about 70/15/15) before making masked copies; masks of 32 and "
        "64 px at random locations. (2) Train a network on the masked RGB image plus a binary mask; output = mask × "
        "prediction + (1 − mask) × input, so observed pixels are kept; L1 loss on the square. (3) A demo that takes a "
        "new photograph and a user-chosen square and returns the masked input and reconstruction. (4) Compare with "
        "simple fills on fixed test masks: masked MAE/MSE per mask size, successes and failures. Network: a small "
        "U-Net (four levels, a few million parameters) "
        "trained from scratch: about 280 images are too few for a large GAN, an M3 Pro GPU trains it at 256×256 in "
        "hours, and no pretrained encoder keeps the ablations clean.",
    ]),
    ("4 Two custom innovation modules", [
        [("Module 1  Edge-guided reconstruction ", True),
         ("(adapted from EdgeConnect, Nazeri et al., 2019). Problem: an L1-trained U-Net fills squares with blur and "
          "loses building outlines and the skyline–sky boundary. Input: masked greyscale image, Canny edges of the "
          "observed region and the mask. Output: a predicted edge map inside the square, fed to the U-Net as a fifth "
          "input channel. Build: a small edge CNN trained with binary cross-entropy on Canny edges of the original, "
          "then frozen. Evaluation: masked MAE/MSE, SSIM and edge F1 inside the square.", False)],
        [("Module 2  Contextual-attention bottleneck ", True),
         ("(simplified from Yu et al., 2018). Problem: for 64 px squares the network rarely sees matching texture, "
          "yet skylines repeat windows, floors and water. Input: the bottleneck feature map and the downsampled mask. "
          "Output: covered-position features replaced by a softmax-weighted sum (cosine similarity) of observed "
          "features, fused by a 1×1 convolution. Evaluation: masked MAE/MSE for 64 vs 32 px and for "
          "building-dense squares.", False)],
    ]),
    ("5 Baseline and evaluation", [
        "Simple baseline: OpenCV Telea inpainting (neighbouring-pixel interpolation), with mean-colour fill as a floor; "
        "both are separate from the U-Net. About 15% of photographs are held out as whole groups before masking; the "
        "hotel source stays in training, so test images come from other photographers. Test masks are generated once "
        "with a fixed seed, saved and shared by every method; the test set is not used for tuning. Metrics: "
        "masked MAE and MSE per mask size, plus PSNR/SSIM. Experiments: basic only, basic + Module 1, "
        "basic + Module 2 and basic + both, 3 seeds each (mean ± std), same test masks.",
    ]),
    ("6 AI use and evidence of your work", [
        "I used Claude (Anthropic) to discuss the topic, write the download and pilot scripts and draft this text. "
        "I ran the scripts, checked every measured number and image, and can provide the conversation records.",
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
