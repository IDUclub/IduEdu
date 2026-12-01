# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/IDUclub/IduEdu/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                  |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|------------------------------------------------------ | -------: | -------: | -------: | -------: | ------: | --------: |
| iduedu/\_\_init\_\_.py                                |        4 |        0 |        0 |        0 |    100% |           |
| iduedu/\_api.py                                       |       34 |       13 |        2 |        0 |     58% |93-96, 111-120 |
| iduedu/\_version.py                                   |        1 |        0 |        0 |        0 |    100% |           |
| iduedu/config.py                                      |      214 |       12 |       70 |        5 |     94% |14-15, 37-39, 47-48, 137-138, 161, 396, 432, 456-\>exit |
| iduedu/constants/\_\_init\_\_.py                      |        1 |        0 |        0 |        0 |    100% |           |
| iduedu/constants/highway\_enums.py                    |       28 |        0 |        0 |        0 |    100% |           |
| iduedu/constants/network\_enums.py                    |       11 |        0 |        0 |        0 |    100% |           |
| iduedu/constants/transport\_specs.py                  |      125 |        2 |       54 |        2 |     98% |   95, 108 |
| iduedu/graph/\_\_init\_\_.py                          |       18 |        0 |        0 |        0 |    100% |           |
| iduedu/graph/adapters.py                              |      122 |       14 |       40 |        6 |     86% |16, 103, 115-117, 121-122, 131-132, 157-164 |
| iduedu/graph/adjacency.py                             |       47 |        3 |       18 |        3 |     91% |14, 86, 107 |
| iduedu/graph/aggregations.py                          |      123 |        2 |       28 |        2 |     97% |  325, 330 |
| iduedu/graph/centrality.py                            |      118 |        1 |       38 |        1 |     99% |       128 |
| iduedu/graph/components.py                            |       84 |       17 |       20 |        7 |     77% |15, 85-91, 108, 113-119, 129, 138, 147, 166-167, 199-\>201, 204, 207 |
| iduedu/graph/editors.py                               |      532 |       79 |      230 |       46 |     80% |77, 79, 81, 83, 88, 90, 99, 101, 103, 108, 114, 116, 121, 123, 164, 166, 250, 260-263, 277, 283, 305, 323, 348, 353-\>358, 391, 393, 397, 399, 401, 403, 439, 461-486, 502, 509, 529, 566, 572, 635-\>645, 657, 769, 783-785, 787, 791, 842-845, 854-858, 925, 949-\>952 |
| iduedu/graph/edits.py                                 |      411 |       17 |      196 |       19 |     94% |67, 264, 283, 285, 320-\>318, 358-\>360, 373, 396-\>395, 399, 430, 434-436, 445, 518-\>522, 527, 541, 556, 560, 562, 571 |
| iduedu/graph/elevation.py                             |      238 |       15 |       68 |       11 |     90% |41-44, 48, 59, 61-\>63, 85, 102, 130, 187, 292-293, 350, 379, 383 |
| iduedu/graph/flows.py                                 |       26 |        1 |        8 |        1 |     94% |        87 |
| iduedu/graph/graph\_inputs.py                         |      150 |       22 |       88 |       23 |     81% |47, 63, 65, 70, 72, 111, 164, 166, 168, 175, 199, 201, 204, 206, 210, 214, 216, 218, 221, 225, 231, 233, 261-\>269 |
| iduedu/graph/io.py                                    |      176 |       22 |       64 |       11 |     84% |48-49, 85, 134-135, 196-197, 199-\>202, 234, 240, 245, 247, 256, 297-\>296, 304-\>303, 322, 325-326, 330-336 |
| iduedu/graph/nx\_utils.py                             |      175 |       21 |       54 |       14 |     83% |34, 86-87, 92-\>95, 99-\>101, 122-\>127, 125-126, 127-\>121, 130-131, 154-159, 165-166, 198-199, 230-\>239, 281, 290, 295, 297-\>300, 302-\>315, 317 |
| iduedu/graph/point\_to\_point.py                      |       42 |        1 |       14 |        1 |     96% |       157 |
| iduedu/graph/routes.py                                |      134 |       10 |       56 |       11 |     89% |53, 57, 87-88, 93, 100, 104-\>106, 134-\>133, 146-147, 203-204, 232-\>236, 237-\>241 |
| iduedu/graph/routing.py                               |      376 |       12 |      158 |       15 |     95% |130, 145, 149, 153, 177, 184, 186, 188, 223, 281-\>278, 287, 302-\>304, 571-\>574, 892, 894 |
| iduedu/graph/routing\_result.py                       |      227 |        7 |       72 |        4 |     96% |18, 28, 46-48, 207, 252 |
| iduedu/graph/segments.py                              |       30 |        1 |        4 |        1 |     94% |        63 |
| iduedu/graph/shortest\_paths.py                       |       64 |        8 |       34 |        8 |     84% |52, 54, 56, 61-62, 71, 75, 77, 102-\>101 |
| iduedu/graph/simplify.py                              |      124 |        3 |       32 |        3 |     96% |25, 48, 110 |
| iduedu/graph/stats.py                                 |      302 |       10 |       74 |       15 |     93% |32-\>35, 45, 53, 70, 89, 196, 260, 272-\>277, 301-\>313, 309-\>311, 357, 390, 416, 422-\>428, 566 |
| iduedu/graph/transformers.py                          |      168 |       16 |       58 |       18 |     84% |58, 108, 125-\>133, 129-132, 148, 189, 191, 193, 196, 208, 210, 213-214, 231-\>234, 301-\>312, 333-\>359, 336, 352-\>359, 354-\>357 |
| iduedu/graph/urban\_graph.py                          |      291 |       30 |       38 |        9 |     88% |176, 199-\>201, 292, 401-403, 412-414, 448-450, 455-457, 476, 680-682, 824-826, 843-845, 874, 966, 1004, 1029, 1065-1067, 1075-1077, 1087-1089, 1142, 1193-1195 |
| iduedu/graph/validation.py                            |      134 |       18 |       72 |       14 |     83% |41, 43, 61, 71-73, 89, 95, 97, 102, 104, 115, 132, 164-165, 187-188, 200 |
| iduedu/graph/within.py                                |       60 |        5 |       26 |        5 |     88% |31, 62, 78, 82, 143 |
| iduedu/graph\_builders/\_\_init\_\_.py                |        0 |        0 |        0 |        0 |    100% |           |
| iduedu/graph\_builders/bike\_builders.py              |      118 |        5 |       26 |        2 |     95% |201-202, 229-230, 265 |
| iduedu/graph\_builders/drive\_walk\_builders.py       |      214 |        5 |       60 |        6 |     96% |47, 112, 189, 335-\>345, 356, 365 |
| iduedu/graph\_builders/gtfs\_builders.py              |      635 |       65 |      256 |       56 |     86% |74, 76, 81-83, 90, 92-94, 97, 101-102, 104, 113-114, 124-125, 127-\>129, 129-\>131, 140-\>147, 143-\>145, 149-151, 181-\>183, 202, 218-220, 300, 326, 340, 344-348, 354, 380, 403, 412-413, 450-451, 458, 474-\>485, 487, 491-492, 507, 517, 523, 535, 546, 606, 622-\>625, 664, 712, 715-\>713, 717, 724, 742, 787, 847-\>858, 877-\>880, 882, 952-\>954, 956, 994, 1073, 1075, 1085, 1089, 1109-1111, 1126-1127 |
| iduedu/graph\_builders/intermodal\_builders.py        |      163 |       10 |       58 |        9 |     91% |33, 36, 75, 115, 164, 178-179, 244-\>246, 308, 327-328 |
| iduedu/graph\_builders/public\_transport\_builders.py |      333 |        9 |      132 |       12 |     95% |64-\>63, 80, 92, 97-98, 130, 139-\>138, 160, 208, 283, 410, 614-\>623, 618-\>620, 620-\>623 |
| iduedu/graph\_builders/street\_builders.py            |      149 |       10 |       42 |        8 |     90% |93-\>95, 107-\>109, 179, 196-197, 199-203, 209-\>211, 231, 303 |
| iduedu/gtfs/\_\_init\_\_.py                           |        3 |        0 |        0 |        0 |    100% |           |
| iduedu/gtfs/merge.py                                  |      203 |       16 |      100 |       12 |     90% |48, 121-\>123, 166, 211, 235-245, 250-\>252, 259, 262, 322, 355-359, 431, 438 |
| iduedu/gtfs/reader.py                                 |       56 |        6 |       22 |        4 |     87% |53, 56, 59, 78-79, 113 |
| iduedu/gtfs/service\_days.py                          |      144 |       19 |       52 |        9 |     85% |70, 82, 97, 122-141, 161, 172, 189, 215, 218 |
| iduedu/gtfs/validation.py                             |       57 |        5 |       30 |        5 |     89% |43, 49, 57, 59, 65 |
| iduedu/osm\_pbf/\_\_init\_\_.py                       |        5 |        0 |        0 |        0 |    100% |           |
| iduedu/osm\_pbf/download.py                           |      148 |       31 |       46 |       10 |     76% |80-83, 120-125, 133-134, 136-137, 152-154, 163-166, 204, 209-210, 213-215, 263, 265-\>272, 268, 270-271, 280 |
| iduedu/osm\_pbf/extract.py                            |      165 |        4 |       84 |        7 |     96% |176, 181, 185-\>190, 191, 248-\>247, 268, 279-\>278 |
| iduedu/osm\_pbf/filters.py                            |      138 |        9 |       50 |        6 |     92% |82, 103, 109, 114, 121, 133-135, 195 |
| iduedu/osm\_pbf/reader.py                             |      372 |       15 |      122 |       16 |     93% |92-95, 124, 133, 190-\>204, 195-\>197, 201-\>203, 221-\>223, 246-\>248, 272, 294, 373-377, 384-\>389, 441, 456-\>455, 465-\>464, 549-\>547, 580, 590-591 |
| iduedu/overpass/\_\_init\_\_.py                       |        0 |        0 |        0 |        0 |    100% |           |
| iduedu/overpass/cache.py                              |       57 |       16 |       10 |        1 |     72% | 59-78, 86 |
| iduedu/overpass/downloaders.py                        |      272 |       68 |       98 |       10 |     75% |37-46, 99-108, 118-122, 137-166, 180-\>182, 182-\>185, 229-238, 275, 395, 402, 507, 552, 577, 582-607 |
| iduedu/overpass/features.py                           |      125 |        3 |       54 |        4 |     96% |125, 142-\>144, 172, 194 |
| iduedu/overpass/parsers.py                            |      539 |       35 |      214 |       25 |     91% |78, 233-234, 256, 264, 296, 311-\>305, 382-384, 411, 490-491, 515-\>520, 521-\>526, 608, 631, 767-768, 769-\>773, 775, 816, 845-846, 876-877, 880-881, 886-\>884, 896-\>895, 924-926, 929, 944, 947-948, 953, 957, 960-961 |
| **TOTAL**                                             | **8486** |  **693** | **3072** |  **457** | **89%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/IDUclub/IduEdu/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/IDUclub/IduEdu/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/IDUclub/IduEdu/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/IDUclub/IduEdu/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2FIDUclub%2FIduEdu%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/IDUclub/IduEdu/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.