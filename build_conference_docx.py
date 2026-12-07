"""Build a conference-style Word manuscript from the measured TRR study."""

import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "Attenuation_Robust_Residual_Restoration_Conference_Paper.docx")

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
RULE = "1F4E79"


def set_run_font(run, name="Times New Roman", size=11, bold=False, italic=False, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def shade_cell(cell, hex_color):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def set_cell_border(cell):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:color"), "BFBFBF")
        tcBorders.append(element)
    tcPr.append(tcBorders)


def paragraph_format(paragraph, before=0, after=8, line=1.08, align="justify", first_line=None):
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line
    align_map = {
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "left": WD_ALIGN_PARAGRAPH.LEFT,
    }
    paragraph.alignment = align_map[align]
    if first_line is not None:
        fmt.first_line_indent = Cm(first_line)


def add_text(paragraph, text, size=11, bold=False, italic=False, color=None):
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic, color=color)
    return run


def body(doc, text, first=True):
    paragraph = doc.add_paragraph()
    paragraph_format(paragraph, before=0, after=8, line=1.08, align="justify", first_line=0.75 if first else None)
    add_text(paragraph, text)
    return paragraph


def mixed_body(doc, parts, first=True):
    paragraph = doc.add_paragraph()
    paragraph_format(paragraph, before=0, after=8, line=1.08, align="justify", first_line=0.75 if first else None)
    for text, kwargs in parts:
        add_text(paragraph, text, **kwargs)
    return paragraph


def heading(doc, text, level=1):
    paragraph = doc.add_paragraph()
    paragraph_format(paragraph, before=14 if level == 1 else 10, after=4, line=1.0, align="left")
    add_text(paragraph, text, size=13 if level == 1 else 12, bold=True, color=NAVY)
    return paragraph


def equation(doc, text):
    paragraph = doc.add_paragraph()
    paragraph_format(paragraph, before=4, after=4, line=1.0, align="center")
    add_text(paragraph, text, size=11, italic=True)
    return paragraph


def caption(doc, text):
    paragraph = doc.add_paragraph()
    paragraph_format(paragraph, before=2, after=10, line=1.0, align="justify")
    add_text(paragraph, text, size=10)
    return paragraph


def figure(doc, filename, width, cap):
    paragraph = doc.add_paragraph()
    paragraph_format(paragraph, before=6, after=2, line=1.0, align="center")
    run = paragraph.add_run()
    run.add_picture(os.path.join(FIG, filename), width=Inches(width))
    caption(doc, cap)


def add_table(doc, headers, rows, bold_cells=None, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.autofit = True
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_text(paragraph, header, size=9, bold=True, color=RGBColor(255, 255, 255))
        shade_cell(cell, RULE)
        set_cell_border(cell)
    for r_index, row in enumerate(rows):
        for c_index, value in enumerate(row):
            cell = table.rows[r_index + 1].cells[c_index]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_index else WD_ALIGN_PARAGRAPH.LEFT
            is_bold = bold_cells and (r_index, c_index) in bold_cells
            add_text(paragraph, value, size=9, bold=is_bold)
            if r_index % 2 == 1:
                shade_cell(cell, "F4F7FB")
            set_cell_border(cell)
    if col_widths:
        for row in table.rows:
            for index, width in enumerate(col_widths):
                row.cells[index].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return table


def header_footer(section):
    header = section.header
    header.is_linked_to_previous = False
    paragraph = header.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    add_text(paragraph, "IEEE conference manuscript  ·  underwater image restoration", size=9, italic=True, color=NAVY)
    footer = section.footer
    footer.is_linked_to_previous = False
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_text(paragraph, "Sohail, Luque-Nieto, and Asorey-Cacheda    ", size=9)
    run = paragraph.add_run()
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr)
    run._r.append(fld_char_end)
    set_run_font(run, size=9)


def build():
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.header_distance = Inches(0.35)
    section.footer_distance = Inches(0.35)
    header_footer(section)

    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    core = document.core_properties
    core.title = "Attenuation-Robust Residual Restoration on a Frozen Underwater Enhancement Model"
    core.author = "Fizzah Sohail; Miguel-Ángel Luque-Nieto; Rafael Asorey-Cacheda"
    core.subject = "Conference manuscript for IEEE/MTS OCEANS or IEEE ICIP"
    core.category = "Conference paper"
    core.comments = "Measured TRR experiment on the frozen E-URM checkpoint."

    title = document.add_paragraph()
    paragraph_format(title, before=0, after=4, line=1.05, align="center")
    add_text(title, "Attenuation-Robust Residual Restoration on a Frozen Underwater Enhancement Model", size=16, bold=True, color=NAVY)

    venue = document.add_paragraph()
    paragraph_format(venue, before=0, after=8, line=1.0, align="center")
    add_text(venue, "Manuscript prepared for an IEEE international conference", size=10, italic=True)
    venue2 = document.add_paragraph()
    paragraph_format(venue2, before=0, after=8, line=1.0, align="center")
    add_text(venue2, "Target venues: IEEE/MTS OCEANS, or IEEE International Conference on Image Processing (ICIP)", size=10, italic=True, color=NAVY)

    authors = document.add_paragraph()
    paragraph_format(authors, before=2, after=2, line=1.0, align="center")
    add_text(authors, "Fizzah Sohail", size=12, bold=True)
    add_text(authors, "1", size=10)
    add_text(authors, ",  Miguel-Ángel Luque-Nieto", size=12, bold=True)
    add_text(authors, "1", size=10)
    add_text(authors, ",  and Rafael Asorey-Cacheda", size=12, bold=True)
    add_text(authors, "2,3", size=10)

    for line in (
        "1 Department of Communication Engineering, Universidad de Málaga, Málaga, Spain",
        "2 Department of Information and Communication Technologies, Universidad Politécnica de Cartagena, Cartagena, Spain",
        "3 People Oriented Smart Technologies Laboratory (POSTLab), European University of Technology",
        "Correspondence: 0611451736@uma.es",
    ):
        affiliation = document.add_paragraph()
        paragraph_format(affiliation, before=0, after=0, line=1.0, align="center")
        add_text(affiliation, line, size=9, italic=True)

    heading(document, "Abstract", level=1)
    body(
        document,
        "Paired underwater enhancement trains a network to match a preferred reference appearance. That objective does not say how the same network behaves when attenuation becomes stronger than the references it was trained to imitate. We freeze the Enhanced Underwater Restoration Model (E-URM) at its published epoch-29 checkpoint and attach a residual head of 135,832 parameters. The head reads the raw image and the frozen enhancement, predicts a backscatter color and a transmission map, and is trained with a pixel term, a Sobel term, a formation-cycle term, and a red-cast term. An ablation removes the transmission gate and applies the residual everywhere. On the locked 89-image UIEB test split, E-URM remains closer to the enhancement references: 22.217 dB and SSIM 0.8825, against 21.047 dB and 0.8621 for the residual head. The ordering changes under a controlled Beer–Lambert degradation of those same references. At depth factor 0.2, E-URM leads by 0.98 dB. At the held-out depth factors 0.6 and 1.0, the residual head leads by 1.06 dB and 1.77 dB. The transmission gate does not improve on the ungated residual. No-reference UCIQE rises under the residual head on UIEB, on Challenge-60, and on a 60-image EUVP-dark sample, while UIQM stays higher for frozen E-URM. The claim of this paper is that measured tradeoff.",
        first=False,
    )
    keys = document.add_paragraph()
    paragraph_format(keys, before=2, after=6, line=1.0, align="left")
    add_text(keys, "Keywords — ", size=11, bold=True, italic=True)
    add_text(keys, "underwater image restoration; frozen enhancement backbone; transmission residual; attenuation sweep; no-reference image quality.", size=11, italic=True)

    heading(document, "1.  Introduction")
    body(document, "Underwater RGB images lose red light faster than green and blue, and backscatter adds a veil that lowers contrast. The revised formation model separates the coefficients of direct transmission from those of backscatter [1]. When only a single RGB frame is available, learned enhancers such as Water-Net and FUnIE-GAN estimate a preferred appearance from examples [2], [3]. Our companion Sensors manuscript studies one such enhancer, E-URM: a residual encoder–decoder with multiscale attention and adaptive color correction, trained to map raw UIEB images onto their paired enhancement references [4]. On 89 held-out images that model reaches 22.217 dB PSNR and SSIM 0.8825, compared with 17.874 dB and 0.7719 for the unprocessed input.")
    body(document, "That result answers a reference-agreement question. It leaves a restoration question open. The UIEB references are selected enhanced appearances, the 60 challenging UIEB images have no reference and were excluded from that study, and the degradation-consistency weight in that training run was zero. A correction that matches a mild reference can still fall away when the water path is longer. This paper keeps the published checkpoint fixed and asks whether a small residual stage, trained with an explicit formation cycle, changes agreement with a clean image as a known depth factor increases.")
    body(document, "The study makes three contributions.", first=False)
    for item in (
        "1) It reports UIQM and UCIQE for the published E-URM checkpoint on the locked UIEB test split, on all 60 Challenge-60 images, and on a fixed 60-image sample of EUVP underwater-dark frames. These sets were outside the Sensors comparison.",
        "2) It adds a 135,832-parameter transmission-residual head on top of frozen E-URM, together with an ablation that removes the transmission gate, and it trains both heads under one protocol.",
        "3) It evaluates restoration on a five-point attenuation sweep of the locked test references. Depth factors 0.6 and 1.0 are held out of training. The sweep is the primary result. The original UIEB pairs are reported so the change in reference agreement stays visible.",
    ):
        paragraph = document.add_paragraph()
        paragraph_format(paragraph, before=0, after=4, line=1.08, align="justify")
        paragraph.paragraph_format.left_indent = Cm(0.75)
        add_text(paragraph, item)

    heading(document, "2.  Related work")
    body(document, "UIEB supplies 890 underwater images with enhancement references and 60 challenging images without a satisfactory reference, together with Water-Net [2]. EUVP contains paired and unpaired collections used for FUnIE-GAN. The local underwater-dark split used here has raw frames only [3]. UIQM combines colorfulness, sharpness, and contrast without a reference [5]. UCIQE summarizes chroma, saturation, and contrast in CIE Lab [6]. Physics-guided networks place a formation model inside the learned mapping. PCAFA-Net couples physically guided color correction with frequency–spatial attention [7]. Sea-Thru recovers scene color when range is known [1].")
    body(document, "E-URM already combines multiscale channel and spatial attention with an image-dependent 3×3 color matrix [4]. This paper does not redesign that backbone. The new stage is a residual function of the raw frame and the frozen output, tied to a formation cycle of the same algebraic form used in model-based underwater restoration. The experiment separates any gain on the depth sweep from the paired UIEB numbers already reported for E-URM.")

    heading(document, "3.  Method")
    heading(document, "3.1  Frozen backbone", level=2)
    body(document, "Let x be a raw RGB image and ŷ = Fθ*(x) the output of E-URM. The parameters θ* are the epoch-29 checkpoint selected by validation PSNR in the Sensors study (73,639,032 trainable parameters). They are loaded, set to evaluation mode, and receive no gradient. Inputs follow that study: OpenCV BGR to RGB, a shared linear resize to 256×256, and the normalization (u/255 − 0.5)/0.5. Metrics are computed after mapping network tensors back to [0, 1].")

    heading(document, "3.2  Transmission-residual head", level=2)
    body(document, "The head Hφ reads the concatenation of x and ŷ, both in [0, 1]. Three stride-2 convolutions produce a 64-channel map at 32×32 from a 32-channel stem. Global pooling and a 1×1 layer predict a backscatter color A in (0, 1)³. Two transposed-convolution towers predict a transmission map and a residual image. Transmission is squashed into [0.05, 0.98]. The residual passes through tanh, and the last residual convolution is initialized at zero, so the head begins as a copy of ŷ.")
    body(document, "The restored image and the reformed raw image are", first=False)
    equation(document, "Ĵ  =  clip( ŷ + g(t) ⊙ R ,  0,  1 )")
    equation(document, "x̃  =  Ĵ ⊙ t  +  A (1 − t)")
    body(document, "For the gated head, g(t) = σ( softplus(β) · (1 − t) ). Low transmission receives a larger residual. The ablation sets g(t) = 1 and is called residual-only. Both heads have 135,832 parameters. Figure 1 shows the data flow.", first=False)
    figure(document, "architecture.png", 6.4, "Fig. 1.  The published E-URM stays frozen. The new head predicts backscatter A, transmission t, and a residual. The cycle compares the reformed image with the raw input.")

    heading(document, "3.3  Objective", level=2)
    body(document, "Training uses real UIEB pairs and synthetic pairs drawn from the training references. The objective is")
    equation(document, "L  =  0.45 L1(Ĵ, J)  +  0.15 LSobel(Ĵ, J)  +  0.30 ‖x̃ − x‖1  +  0.10 Lcast(Ĵ)")
    body(document, "LSobel is the L1 distance between grayscale Sobel magnitudes, with the luminance weights 0.299, 0.587, and 0.114. Lcast penalizes a green or blue channel mean that exceeds the red mean. Gradients are clipped at global norm 1. The head is selected by the lowest validation loss on the 89 real validation pairs. Test images are not used for training or for checkpoint selection.", first=False)

    heading(document, "3.4  Synthetic attenuation", level=2)
    body(document, "A clean reference J is degraded with fixed, spatially constant, per-channel transmission. With rates (ρR, ρG, ρB) = (2.0, 1.5, 0.8) and veil A = (0.35, 0.62, 0.72),")
    equation(document, "tc(d)  =  exp(−d ρc) ,     Ic  =  Jc tc(d)  +  Ac (1 − tc(d))")
    body(document, "Training sees only d ∈ {0.4, 0.8}, applied to the 712 training references, together with the real raw training images. The locked test references are degraded at d ∈ {0.2, 0.4, 0.6, 0.8, 1.0}. Factors 0.2, 0.6, and 1.0 never appear in training. No blur and no extra noise are added, so the sweep isolates attenuation and veil. Frozen E-URM outputs used as training inputs are stored as 8-bit RGB. Every number in Section 4 is computed from a fresh full-precision forward pass.", first=False)

    heading(document, "4.  Experiments")
    heading(document, "4.1  Protocol", level=2)
    body(document, "The UIEB filename split is the locked Sensors split: 712 train, 89 validation, and 89 test images, seed 2026. Pairing is by filename stem against the reference-890 folder. Challenge-60 contributes 60 images and no reference. From EUVP underwater-dark trainA (1,478 frames, no local reference folder), 60 paths are drawn without replacement with seed 2026.")
    body(document, "The optimizer is AdamW with learning rate 10⁻³ and weight decay 10⁻⁴, batch size 8, for 8 epochs, on CPU. The gated head is the epoch-7 checkpoint (validation loss 0.0611). The residual-only head is the epoch-8 checkpoint (validation loss 0.0605). PSNR and SSIM follow the Sensors definitions: peak 1, an 11×11 Gaussian window with σ = 1.5, C1 = 0.0001, C2 = 0.0009, valid convolution, and the mean of the three RGB channels [8]. UIQM follows Panetta, Gao, and Agaian with weights 0.0282, 0.2953, and 0.6765 [5]. UCIQE follows Yang and Sowmya with weights 0.4680, 0.2745, and 0.2576 [6]. Paired changes use a 100,000-draw bootstrap over images, seed 2026, and the 2.5 and 97.5 percentiles.")
    body(document, "Re-running the frozen checkpoint reproduces the published test means to the reported precision: the unprocessed input scores 17.874 dB and SSIM 0.7719, and E-URM scores 22.217 dB and SSIM 0.8825.")

    heading(document, "4.2  Original UIEB pairs", level=2)
    body(document, "Table I gives means on the 89 test pairs. E-URM is the strongest match to the enhancement references in PSNR, SSIM, and UIQM. Both residual heads raise UCIQE and the red-to-green mean ratio. The mean red-to-green ratio of the resized references themselves is 0.783. E-URM lands at 0.811. The gated head lands at 1.004, so the cast penalty pushes red past the reference average.")
    caption(document, "TABLE I.  Locked UIEB test split, 89 images at 256×256. Bold marks the best score in each metric column.")
    add_table(
        document,
        ["Method", "PSNR (dB)", "SSIM", "UIQM", "UCIQE", "Red/green"],
        [
            ["Input", "17.874", "0.7719", "2.240", "23.19", "0.509"],
            ["E-URM, frozen", "22.217", "0.8825", "2.248", "28.97", "0.811"],
            ["TRR, gated", "20.781", "0.8632", "2.218", "30.13", "1.004"],
            ["Residual only", "21.047", "0.8621", "2.218", "30.07", "0.984"],
        ],
        bold_cells={(1, 1), (1, 2), (1, 3), (2, 4)},
    )
    body(document, "The paired change from E-URM to the gated head is −1.436 dB in PSNR (95% interval [−1.847, −1.017]), −0.0192 in SSIM ([−0.0233, −0.0152]), −0.030 in UIQM ([−0.037, −0.023]), and +1.16 in UCIQE ([0.90, 1.45]). Figure 2 plots, for each test image, the E-URM gain over the input in PSNR against the E-URM gain in UIQM. The two axes do not move together. A large reference-PSNR gain is not a large UIQM gain. Figure 3 shows the largest, median, and smallest gated-head PSNR changes relative to E-URM: 8288.png at +3.90 dB, 137_img_.png at −1.60 dB, and 9554.png at −5.95 dB. The negative cases are visibly redder than the reference.", first=False)
    figure(document, "agreement_scatter.png", 4.8, "Fig. 2.  Each point is one of the 89 test images. Horizontal axis: E-URM PSNR minus the input. Vertical axis: E-URM UIQM minus the input.")
    figure(document, "uieb_qualitative.png", 6.5, "Fig. 3.  Rows, top to bottom: 8288.png (+3.90 dB), 137_img_.png (−1.60 dB), and 9554.png (−5.95 dB), ordered by gated TRR PSNR minus E-URM PSNR. Columns: input, frozen E-URM, gated TRR, residual only, and the UIEB reference.")
    body(document, "E-URM loses both PSNR and SSIM relative to the input on 13 of 89 images: 299, 730, 696, 569, 255, 201, 729, 370, 753, 506, 278, 345, and 330. The gated head raises PSNR above E-URM on 2 of those 13 images, 730 and 370. The residual stage does not repair that failure set.")

    heading(document, "4.3  Attenuation sweep", level=2)
    body(document, "Table II and Figure 4 are the restoration result. The score is PSNR against the clean resized reference after that reference has been attenuated. At depth 0.2, frozen E-URM is best, at 23.979 dB. At depth 0.4, which was seen in training, E-URM at 23.305 dB and residual-only at 23.243 dB are close, and the gated head is lower at 22.477 dB. From depth 0.6 upward, including the held-out factors 0.6 and 1.0, residual-only is best. At depth 0.8 the margin over E-URM is 2.68 dB (22.070 against 19.389). At depth 1.0 it is 1.77 dB (19.331 against 17.563). SSIM follows the same ordering at these three depths. At depth 1.0, residual-only reaches 0.8155, the gated head 0.8114, and E-URM 0.7981.")
    caption(document, "TABLE II.  Mean PSNR (dB) on 89 attenuated test references. Asterisks mark depths used while training the heads. E-URM was not trained on this degradation. Bold marks the best learned method at each depth.")
    add_table(
        document,
        ["Depth", "Input", "E-URM", "TRR gated", "Residual only"],
        [
            ["0.2", "23.050", "23.979", "22.352", "22.998"],
            ["0.4*", "18.296", "23.305", "22.477", "23.243"],
            ["0.6", "15.943", "21.540", "22.141", "22.602"],
            ["0.8*", "14.522", "19.389", "21.556", "22.070"],
            ["1.0", "13.581", "17.563", "18.693", "19.331"],
        ],
        bold_cells={(0, 2), (1, 2), (2, 4), (3, 4), (4, 4)},
    )
    figure(document, "depth_psnr.png", 5.3, "Fig. 4.  PSNR versus the clean reference as the depth factor increases. Residual-only falls more slowly than frozen E-URM once the factor passes 0.5.")
    body(document, "The red-to-green ratio of the clean references is 0.783. At depth 1.0 the attenuated input falls to 0.601, E-URM recovers to 0.767, residual-only to 0.933, and the gated head to 0.968 (Fig. 5). The residual heads recover red more aggressively than the reference average. Their PSNR advantage at large depth is pixel agreement with the clean image. It is not evidence that a ratio of 1 is the right color target.")
    figure(document, "depth_red_ratio.png", 5.3, "Fig. 5.  Mean red divided by mean green. The clean-reference average on this test split is 0.783.")
    body(document, "The gate is the weaker of the two heads at every depth in Table II. Conditioning the residual on predicted transmission does not improve this sweep. The formation cycle and the residual image produce the curve. The gate does not.")

    heading(document, "4.4  Images without a reference", level=2)
    body(document, "Table III reports UIQM and UCIQE where no enhancement reference exists. On Challenge-60, E-URM raises UIQM on 59 of 60 images (mean gain 0.186, interval [0.156, 0.218]). The gated head raises UIQM on 53 of 60 images (mean gain 0.122, interval [0.093, 0.151]) and raises UCIQE above E-URM by 1.39 (interval [1.05, 1.76]). On the EUVP-dark sample the same pattern is smaller: the E-URM UIQM gain is 0.063 (interval [0.044, 0.083]), and the gated-head UCIQE gain over E-URM is 0.49 (interval [0.37, 0.62]). Figure 6 shows the Challenge-60 UIQM spread.")
    caption(document, "TABLE III.  No-reference means. EUVP-dark is a 60-image sample drawn with seed 2026, not the full 1,478-frame folder.")
    add_table(
        document,
        ["Set", "Method", "UIQM", "UCIQE"],
        [
            ["Challenge-60", "Input", "2.144", "19.94"],
            ["Challenge-60", "E-URM", "2.330", "26.45"],
            ["Challenge-60", "TRR gated", "2.265", "27.84"],
            ["Challenge-60", "Residual only", "2.253", "27.53"],
            ["EUVP-dark, 60", "Input", "2.146", "27.20"],
            ["EUVP-dark, 60", "E-URM", "2.208", "28.88"],
            ["EUVP-dark, 60", "TRR gated", "2.182", "29.37"],
            ["EUVP-dark, 60", "Residual only", "2.175", "29.30"],
        ],
        bold_cells={(1, 2), (2, 3), (5, 2), (6, 3)},
    )
    figure(document, "challenge_uiqm.png", 5.2, "Fig. 6.  UIQM on all 60 Challenge-60 images. Boxes omit outliers so the central mass remains readable.")
    figure(document, "challenge_qualitative.png", 6.2, "Fig. 7.  Challenge-60 rows ordered by gated-head UIQM minus E-URM UIQM: largest gain, median, and largest drop. This set has no reference column.")

    heading(document, "4.5  Training curve and model size", level=2)
    body(document, "Figure 8 is the gated-head objective. Training loss falls from 0.0659 to 0.0532. Validation loss is lowest at epoch 7. The head is about 0.18% of the frozen backbone: 135,832 parameters against 73,639,032. The run used PyTorch 2.7.1 on CPU. Caching the frozen training forwards took 1,863 seconds. Cache, both trainings, and evaluation together took 89 minutes.")
    figure(document, "training_curve.png", 5.0, "Fig. 8.  Gated TRR objective on the cached training mixture and on the 89 real validation pairs. The tested checkpoint is epoch 7.")

    heading(document, "5.  Discussion")
    body(document, "The depth curve is the result the Sensors manuscript does not contain, because that training run did not apply a formation model and did not test held-out attenuation. Frozen E-URM, trained only to imitate UIEB references, falls as the synthetic path lengthens, from 23.979 dB at depth 0.2 to 17.563 dB at depth 1.0. The residual-only head moves from 22.998 dB to 19.331 dB over the same points and is ahead at every tested factor of 0.6 and above. That set includes two factors the head never saw during training.")
    body(document, "The original test pairs point the other way. The residual-only row of Table I gives up 1.17 dB of PSNR and 0.020 of SSIM relative to E-URM. That is the cost of the cast term and of fitting the synthetic veil. Figure 3 shows the cost directly: 9554.png is driven redder than its reference. UCIQE increases in the same comparisons where UIQM and reference PSNR decrease. The three scores are not substitutes for one another.")
    body(document, "The transmission gate was intended to protect pixels that are already clear. On this protocol it does not. Residual-only wins the sweep and is also slightly closer to the UIEB references in PSNR. These checkpoints do not support a claim that the gate helps.")
    body(document, "The limits belong in the paper. One seed and eight epochs fix the heads. The veil and the three rates are a laboratory formation model, not a measured water body. The sweep has no sensor noise and no blur. Challenge-60 and the EUVP sample have no paired target, so UIQM and UCIQE are the only scores there, and both can rise from contrast or chroma changes that a viewer would reject. The 13-image E-URM failure set is almost unchanged. A useful next run would lower the cast weight until the test-set red-to-green ratio stays near 0.78, and would then repeat Table II.")

    heading(document, "6.  Conclusion")
    body(document, "A 135,832-parameter residual head, trained on frozen E-URM outputs with a formation cycle, improves PSNR and SSIM relative to that frozen model when a known attenuation factor is 0.6, 0.8, or 1.0. The margin at the held-out factor 1.0 is 1.77 dB for the ungated residual. On the original 89 UIEB test pairs the published E-URM checkpoint remains ahead, at 22.217 dB and SSIM 0.8825 against 21.047 dB and 0.8621. The transmission gate does not improve either comparison. UIQM favors E-URM on the paired test, on Challenge-60, and on the EUVP-dark sample. UCIQE favors the residual heads. These measurements support residual restoration as an attenuation-robust stage after E-URM, and they keep the published enhancement numbers as the better description of agreement with the UIEB references.")

    heading(document, "References")
    references = [
        "[1]  D. Akkaynak and T. Treibitz, “Sea-Thru: A method for removing water from underwater images,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2019, pp. 1682–1691.",
        "[2]  C. Li, C. Guo, W. Ren, R. Cong, J. Hou, S. Kwong, and D. Tao, “An underwater image enhancement benchmark dataset and beyond,” IEEE Trans. Image Process., vol. 29, pp. 4376–4389, 2020.",
        "[3]  M. J. Islam, Y. Xia, and J. Sattar, “Fast underwater image enhancement for improved visual perception,” IEEE Robot. Autom. Lett., vol. 5, no. 2, pp. 3227–3234, 2020.",
        "[4]  F. Sohail, M.-Á. Luque-Nieto, and R. Asorey-Cacheda, “Underwater image enhancement with multiscale attention and adaptive color correction,” submitted to Sensors, 2026.",
        "[5]  K. Panetta, C. Gao, and S. Agaian, “Human-visual-system-inspired underwater image quality measures,” IEEE J. Ocean. Eng., vol. 41, no. 3, pp. 541–551, 2016.",
        "[6]  M. Yang and A. Sowmya, “An underwater color image quality evaluation metric,” IEEE Trans. Image Process., vol. 24, no. 12, pp. 6062–6071, 2015.",
        "[7]  K. Cheng, L. Zhao, X. Xue, J. Liu, H. Li, and H. Liu, “PCAFA-Net: A physically guided network for underwater image enhancement with frequency–spatial attention,” Sensors, vol. 25, no. 6, art. 1861, 2025.",
        "[8]  Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, “Image quality assessment: From error visibility to structural similarity,” IEEE Trans. Image Process., vol. 13, no. 4, pp. 600–612, 2004.",
    ]
    for item in references:
        paragraph = document.add_paragraph()
        paragraph_format(paragraph, before=0, after=3, line=1.0, align="justify")
        paragraph.paragraph_format.left_indent = Cm(0.75)
        paragraph.paragraph_format.first_line_indent = Cm(-0.75)
        add_text(paragraph, item, size=10)

    heading(document, "Data and code statement")
    body(document, "The frozen backbone is the epoch-29 E-URM checkpoint in Underwater-Image-Enhanncement-and-Restoration-main. This conference study is kept in the separate folder Conference-Paper-TRR. Training and evaluation are implemented in run_trr_experiment.py. Measured tables are stored in runs/results.json, uieb_test_metrics.csv, depth_sweep.csv, challenge60_noref.csv, and euvp_dark60_noref.csv. The tested heads are runs/trr.pt at epoch 7 and runs/residual_only.pt at epoch 8. UIEB, Challenge-60, and EUVP are used under their published dataset terms. This manuscript reports one CPU run at seed 2026.", first=False)

    document.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
