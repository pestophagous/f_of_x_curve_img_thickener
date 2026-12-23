# Thicken Lines

`thicken_lines.py` makes the lines in a plot image easier to see, while leaving
text labels alone. Lines get thicker, and lines too faint against the white
background also get a black dashed highlight.

The image is modified in place, after a copy of the original is saved to the
temp directory.

```
pip install -r requirements.txt
python thicken_lines.py path/to/image.png
```

| Input | Output |
|---|---|
| ![Plot with thin lines](readme_images/input.png) | ![Same plot with thicker lines and a dashed highlight](readme_images/output.png) |
