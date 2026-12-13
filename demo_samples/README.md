# Demo Skyline Samples (`demo_samples/`)

Four validation-split skyline photographs (covering all three cities and all three semantic regions),
preprocessed with `load_square(..., size=256)` into lossless 256x256 PNGs so the standalone CLI
(`src/demo_inpaint.py`) and `demo_quickstart.ipynb` run offline in seconds with bit-identical metrics.
The held-out 62-photo test split remains strictly untouched.

| File | City | Typical Region | Recommended Hole `(x, y, side)` | Manifest Entry | Licence | Source |
|---|---|---|---|---|---|---|
| `hk_rooftop_val.png` | Hong Kong | Rooftop-Sky Edge | `(164, 34, 64)` | `photos/香港/17028306858_479dae63ac_b.jpg` | CC BY 2.0 | [Flickr（经 Openverse）](https://www.flickr.com/photos/129640646@N03/17028306858) |
| `shanghai_bund_val.png` | Shanghai | Rooftop-Sky Edge | `(152, 114, 64)` | `photos/上海/Postcard_View_From_The_Bund_(15574514725).jpg` | CC BY 2.0 | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Postcard_View_From_The_Bund_(15574514725).jpg) |
| `manhattan_facade_val.png` | Manhattan | Building Facade | `(65, 103, 64)` | `photos/曼哈顿/Lower_Manhattan_skyline_from_New_York_Harbor,_New_York.jpg` | CC BY-SA 4.0 | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Lower_Manhattan_skyline_from_New_York_Harbor,_New_York.jpg) |
| `manhattan_sky_val.png` | Manhattan | Sky or Water | `(126, 34, 64)` | `photos/曼哈顿/LowerManhattanSept2014.jpg` | CC BY-SA 2.0 | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:LowerManhattanSept2014.jpg) |
