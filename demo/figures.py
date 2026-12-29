"""Build the technical guide's figures directly from the three models and MNIST."""
from PIL import Image, ImageDraw, ImageFont

from accuracy_18b import model as numpy18
from mnist_data import ROOT, dataset
from model_size.paired import model as paired
from model_size.sketch import model as sketch

OUT = ROOT / '.work' / 'demo'
PURPLE = '#6531de'
SLATE = '#3a4861'


def tile(ink, color):
    mask = Image.fromarray(ink).resize((112, 112), Image.Resampling.NEAREST)
    return Image.composite(Image.new('RGB', mask.size, color),
                           Image.new('RGB', mask.size, 'white'), mask)


def guides(model, ids, filename):
    paths = model.draw(ids, perturb=False)
    chart = Image.new('RGB', (1280, 208), 'white')
    draw = ImageDraw.Draw(chart)
    label = ImageFont.load_default(size=34)
    code = ImageFont.load_default(size=23)
    for digit, path in enumerate(paths):
        x = 64 + 128 * digit
        draw.text((x, 30), str(digit), font=label, fill=PURPLE, anchor='mm')
        chart.paste(tile(path, '#141419'), (x - 56, 52))
        draw.text((x, 180), str(ids[digit]), font=code, fill=SLATE, anchor='mm')
    chart.save(OUT / filename)


def pairs():
    first, second = paired.stroke_pairs()
    chart = Image.new('RGB', (1280, 248), 'white')
    for i in range(10):
        chart.paste(tile(first[i], PURPLE), (8 + 128 * i, 8))
        chart.paste(tile(second[i], SLATE), (8 + 128 * i, 128))
    chart.save(OUT / 'pairs.png')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    guides(sketch, sketch.decode((ROOT / 'model_size' / 'sketch' / 'model.bin').read_bytes()), 'guides.png')
    ids, _, _ = numpy18.decode((ROOT / 'accuracy_18b' / '18B.bin').read_bytes())
    guides(numpy18, ids, 'numpy18-guides.png')
    pairs()
    images, _ = dataset('t10k')
    for index in [43, 92, 95, 114]:
        tile(images[index], '#141419').save(OUT / f'test-{index}.png')
