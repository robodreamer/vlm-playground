# Bundled detective media

This directory contains original project assets plus normalized Creative Commons media.

## Original samples

These files may be redistributed under the repository's MIT license.

- `workshop_mystery.png` was created with OpenAI's built-in image generation tool on
  2026-08-26. Prompt: “Create a realistic, original landscape photograph for a
  computer-vision photo detective demo. Scene: a cozy but slightly cluttered maker
  workshop after a harmless minor mystery. On a wooden workbench is a tipped blue paint
  cup with a small fresh spill; several distinct blue paw prints lead across the bench
  toward an open doorway; only the tip of an orange cat's tail is subtly visible behind
  the door. Also include a wall clock, an open blank sketchbook, a small tray of screws, a
  desk lamp, and a yellow parcel on a shelf. Natural late-afternoon window light, rich
  visual detail, believable spatial relationships, wide 16:9 composition, no people, no
  brands, no logos, no readable text, no watermark. Make the clues clear enough to find
  when zooming but not so obvious that the mystery is trivial.”
- `studio_security.mp4` and its poster are generated deterministically by
  `tools/generate_detective_video.py` using Pillow and FFmpeg.

## Online photographic samples

The files below were downloaded from Wikimedia Commons by
`tools/fetch_online_samples.py`. Images were resized to a maximum of 1600 × 1200 pixels
and saved as optimized JPEGs. Videos were resized to 960 pixels wide, transcoded to H.264
MP4, and had their audio tracks removed. No other creative changes were made.

| Local file | Work and source | Creator | License |
| --- | --- | --- | --- |
| `real_workshop.jpg` | [Man in a messy workshop](https://commons.wikimedia.org/wiki/File:Man_in_a_messy_workshop_(Unsplash).jpg) | NeONBRAND | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `fruit_stand.jpg` | [Fruit Stand](https://commons.wikimedia.org/wiki/File:Fruit_Stand_(43259059695).jpg) | Ella Olsson | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `cat_approach.mp4` | [Cat Jumpscare](https://commons.wikimedia.org/wiki/File:Cat_Jumpscare.webm) | Panini! | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `street_traffic.mp4` | [Street traffic](https://commons.wikimedia.org/wiki/File:Street_traffic.webm) | Editor | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |

The original download SHA-1 checksums are pinned in the fetch script. The CC BY works
remain under their respective Creative Commons licenses; the repository's MIT license
does not replace those asset licenses.
