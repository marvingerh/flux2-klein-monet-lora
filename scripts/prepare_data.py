"""Build data/train and data/val (images + metadata.jsonl) and data/captions.csv from data/raw.

Captions describe content, light and viewpoint, but never name the artist or the
movement, so the style is tied to the trigger word. Visible signatures are captioned
so they are less likely to become part of the style.
Edit captions HERE and re-run; the other files are generated.
"""
import csv
import json
import shutil
from pathlib import Path

TRIGGER = "clmnt style"
DATA = Path(__file__).resolve().parent.parent / "data"

# id: (split, caption, signature position or None)
ITEMS = {
    # train
    103139: ("train", "a stone bridge with wide arches crossing a river, factory chimneys in the hazy background, gray-green overcast light", "lower left"),
    14598: ("train", "a pebble beach with fishermen beside wooden boats, a bright blue rowboat, dark-sailed boats on calm water, a village along the shore, cloudy gray sky", "lower right"),
    14620: ("train", "two figures, one with a pink parasol, standing on a grassy cliff above the sea, small white sailboats on the horizon, sunny blue sky with scattered clouds", "lower right"),
    14634: ("train", "a village with a church tower on a hillside seen across a river, reflections in pale violet water, soft pink and green daylight", "lower left"),
    16544: ("train", "a low bridge over a wide river with a steam train crossing, a faint tower in the distance, yellow and pale green fog", "lower right"),
    16549: ("train", "a still life of apples and a basket of grapes on a white tablecloth, seen from above at an angle, dark brown background", "upper left"),
    16554: ("train", "a child in a white dress holding a hoop on a garden terrace, blue and white flower pots, a woman in the doorway of an ivy-covered house, sunny blue sky", "lower right"),
    16560: ("train", "a single brown grain stack in a snow-covered field, blue wooded hills behind, overcast sky with a pale sun", "lower right"),
    16564: ("train", "misty river water mirroring the trees on its bank, nearly symmetrical reflection, pale lavender and blue morning haze", "lower left"),
    16568: ("train", "water lilies floating on a deep blue pond, pink and white blossoms, tree reflections, seen from above with no horizon", "lower right"),
    16571: ("train", "a steam locomotive arriving in a train station under a large glass and iron roof, crowds on the platform, clouds of white and gray smoke", "lower left"),
    16579: ("train", "a village with a church tower on a hillside seen across a river, glowing orange and pink at sunset, long reflections in the water", "lower left"),
    20535: ("train", "a curved beach with small boats below tall chalk cliffs, a red-sailed boat on green water, seen from above, clouds in warm light", "lower right"),
    20545: ("train", "rugged dark red rocks rising from a sea inlet, sparkling reflections on deep blue-green water, cloudy sky", "lower right"),
    20701: ("train", "a stone bridge with wide arches crossing a river, traffic glinting in the sun, chimneys barely visible in violet and pink haze", "lower right"),
    4887: ("train", "pale purple irises with long curving green leaves beside a pond, close view from above, dense green and blue tones", "lower right"),
    59927: ("train", "fishing boats pulled up on a beach beside thatched boat huts and a stone house, rough green sea with breaking waves, gray sky", "lower right"),
    64818: ("train", "two grain stacks, one small and one large, in a harvested field, a line of trees and hills behind, warm late summer light with long shadows", "lower left"),
    81537: ("train", "twisting pine trees on a hillside with a sunlit coastal town and blue sea visible between the branches, bright southern light", "lower left"),
    81539: ("train", "a woman in a striped dress sitting under a tree on a riverbank beside a moored rowboat, village houses on the far shore reflected in the water, bright daylight", "lower left"),
    81540: ("train", "boats with dark red sails leaving a beach, a crowd on the shore, boat huts and a stone house with green shutters in the foreground, turquoise sea, seen from above", "lower left"),
    81545: ("train", "two snow-dusted grain stacks in a winter field, orange sunset sky, blue and violet shadows on the snow", "lower right"),
    86998: ("train", "a snow-covered village with red houses and a small arched bridge, a mountain behind, bare trees, pale winter light", "lower left"),
    87088: ("train", "an arched wooden footbridge over a pond filled with water lilies, weeping willow and dense reeds, deep green and red tones", None),
    97933: ("train", "water lilies drifting on a murky green and brown pond, cloudy reflections, loose broad brushwork, seen from above with no horizon", None),
    # val: scenes with no near-twin in train
    14630: ("val", "a palace facade with arched windows on a canal, a gondola moored in front, shimmering blue-green water, cool light", "lower left"),
    16542: ("val", "a small stone cottage with a chimney on a cliff top above the sea, a hedge running beside it, hazy pale blue light", "lower left"),
    16584: ("val", "the silhouette of a large gothic building with towers beside a river, blue fog, pink clouds, a small boat on the water", "lower right"),
    4783: ("val", "a field of red poppies with a tall slender poplar and round trees, blue hills in the distance, clear blue sky", "lower right"),
    81546: ("val", "a river running through a steep rocky valley, a small bare tree by the water, hills in purple and green, bright daylight", "lower left"),
    # excluded: grain stacks would otherwise be 6 of 33 images
    100191: ("excluded", "", None),
    111318: ("excluded", "", None),
    14624: ("excluded", "", None),
}


def main():
    raw = {int(p.name.split("-")[0]): p for p in (DATA / "raw").glob("*.jpg")}
    if raw.keys() != ITEMS.keys():
        raise SystemExit(f"raw/ and ITEMS differ: {sorted(raw.keys() ^ ITEMS.keys())}")
    rows = []
    for key, (split, text, sig) in ITEMS.items():
        src, caption = raw[key], ""
        if split != "excluded":
            caption = f"{TRIGGER} painting of {text}"
            if sig:
                caption += f", artist signature in the {sig} corner"
            # Name by id only: the datasets library guesses splits from words in file names,
            # and "...normandy-train..." made it load that one image as the whole training set.
            dest = DATA / split / f"{key}.jpg"
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(src, dest)
        rows.append([src.name, split, caption])
    with open(DATA / "captions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "split", "caption"])
        writer.writerows(rows)
    for split in ("train", "val"):
        lines = [json.dumps({"file_name": f"{f.split('-')[0]}.jpg", "text": c}) for f, s, c in rows if s == split]
        (DATA / split / "metadata.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for split in ("train", "val", "excluded"):
        print(split, sum(r[1] == split for r in rows))


if __name__ == "__main__":
    main()
