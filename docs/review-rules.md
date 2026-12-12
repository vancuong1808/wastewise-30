# Review rules

These rules apply every time a person or agent looks at images and decides `keep`, `relabel` or `drop`. They cover the alistairking cleaning (step 1), external batches (step 2) and the restore pass (steps 3–4).

The question for each image is: **is this a usable training example of a household waste item of the labelled class?**

## keep
- The labelled object is clearly the main subject.
- Studio product photos, renders and piles of the item are fine.
- `newspaper` / `magazines`: a real page or cover.
- `clothing`: a garment alone, on a hanger, on a mannequin, or folded or piled.

## relabel
- The image clearly shows one of the other 30 classes. Write the exact class name in `new_label`.

## drop
- The object is missing or is not the main subject.
- Infographics, charts, maps, posters, templates, screenshots, logos.
- Shop or office interiors where the item is not the subject.
- A similar but wrong object:
  - an aluminium foil tray or steel pan in `*_food_cans`;
  - desk trays or binder clips in `office_paper`;
  - plastic tubs in `glass_*`;
  - beverage cans or detached lids in the food-can classes.
- Exact or near duplicates of an image that is already kept. Duplicate exclusions found by the leak checks cannot be overridden by review.

## Ambiguous pairs
- Not sure between `aluminum_food_cans` and `steel_food_cans`, or between `cardboard_boxes` and `cardboard_packaging`: keep the current label.
- The same image filed under both classes of a pair is dropped, because neither label can be trusted.

## Train-only restore (later policy)

Some images fail the `keep` rules above but still show the object clearly with a correct label. These come back as **train-only**; they never go to validation or test:
- `stylized`: drawings, renders, newspaper templates and digital pages that clearly show the object. Text-heavy infographics, charts and logos still stay out.
- `worn`: clothing worn by a person. `src/crop_worn.py` cuts out the garment and removes the face, then a person reviews each crop.
- `restored`: clothing racks and piles that the automatic off-topic filter dropped by mistake.

## External images
- Use only images whose licence can be verified per image: CC0, CC BY, CC BY-SA, or the dataset's own terms.
- Record the author and source.
- Never guess a licence or a label.
- External images are train-only.
- External images may be at most 50% of a class. `clothing` is the exception the user approved, at about 75%.
