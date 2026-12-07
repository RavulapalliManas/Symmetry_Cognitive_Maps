from io import BytesIO
from pathlib import Path
from pypdf import PageObject, PdfReader, PdfWriter
from pypdf.generic import RectangleObject
from reportlab.pdfgen.canvas import Canvas
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])

def save(page, name):
    writer = PdfWriter()
    writer.add_page(page)
    writer.write(dst / name)

def overlay(page, draw):
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(float(page.mediabox.width), float(page.mediabox.height)))
    draw(canvas)
    canvas.save()
    page.merge_page(PdfReader(stream).pages[0])

overview = PdfReader(src / 'fig1_overview.pdf').pages[0]
width = float(overview.mediabox.width)
height = float(overview.mediabox.height)
top, bottom = 125, 294
overview.cropbox = RectangleObject((0, height-bottom, width, height-top))
setup = PageObject.create_blank_page(width=width, height=bottom-top)
setup.merge_translated_page(overview, 0, bottom-height)
def erase_panel_letter(canvas):
    canvas.setFillColorRGB(245/255,247/255,251/255)
    canvas.rect(9.3, 152.3, 6.9, 10.8, stroke=0,fill=1)
overlay(setup, erase_panel_letter)
save(setup, 'fig_symmetry_setup.pdf')

edit = PdfReader(src / 'fig_parity_edit.pdf').pages[0]
def relabel(canvas):
    h = float(edit.mediabox.height)
    for x, label in zip((4.23, 192.13, 367.59), 'efg'):
        canvas.setFillColorRGB(1, 1, 1)
        canvas.rect(x-.7, h-31, 6.8, 11.5, stroke=0, fill=1)
        canvas.setFillColorRGB(.11,.17,.25)
        canvas.setFont('Helvetica-Bold', 8)
        canvas.drawString(x, h-28.35, label)
overlay(edit, relabel)
save(edit, 'fig_parity_edit_panel_efg.pdf')
