# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/IDUclub/IduEdu/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                  |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|------------------------------------------------------ | -------: | -------: | -------: | -------: | ------: | --------: |
| iduedu/\_\_init\_\_.py                                |        4 |        0 |        0 |        0 |    100% |           |
| iduedu/\_api.py                                       |       37 |       13 |        2 |        0 |     62% |108-111, 126-135 |
| iduedu/\_renamed.py                                   |       21 |        0 |        8 |        0 |    100% |           |
| iduedu/\_version.py                                   |        1 |        0 |        0 |        0 |    100% |           |
| iduedu/config.py                                      |      218 |       10 |       70 |        5 |     95% |14-15, 37-39, 47-48, 170, 405, 441, 465-\>exit |
| iduedu/constants/\_\_init\_\_.py                      |        1 |        0 |        0 |        0 |    100% |           |
| iduedu/constants/highway\_enums.py                    |       28 |        0 |        0 |        0 |    100% |           |
| iduedu/constants/network\_enums.py                    |       11 |        0 |        0 |        0 |    100% |           |
| iduedu/constants/transport\_specs.py                  |      125 |        2 |       54 |        2 |     98% |   94, 107 |
| iduedu/example\_data.py                               |       59 |        0 |       18 |        0 |    100% |           |
| iduedu/graph/\_\_init\_\_.py                          |       23 |        0 |        0 |        0 |    100% |           |
| iduedu/graph/adapters.py                              |      122 |       14 |       40 |        6 |     86% |16, 103, 115-117, 121-122, 131-132, 157-164 |
| iduedu/graph/adjacency.py                             |       47 |        3 |       18 |        3 |     91% |14, 86, 107 |
| iduedu/graph/aggregations.py                          |      140 |        2 |       34 |        2 |     98% |  403, 408 |
| iduedu/graph/centrality.py                            |      163 |        2 |       58 |        3 |     98% |143, 264-\>266, 284 |
| iduedu/graph/components.py                            |       84 |       16 |       20 |        7 |     78% |15, 85-91, 108, 113-119, 138, 147, 166-167, 199-\>201, 204, 207 |
| iduedu/graph/edit\_crossings.py                       |      665 |       22 |      284 |       20 |     95% |97-\>exit, 203, 446-448, 464, 467-\>454, 482, 484, 486-487, 498, 507-\>exit, 588, 614, 636-\>635, 667, 695, 697, 705, 742-743, 749, 778-780 |
| iduedu/graph/editors.py                               |      535 |       78 |      226 |       45 |     81% |77, 79, 81, 83, 88, 90, 99, 101, 103, 108, 114, 116, 121, 123, 164, 166, 250, 260-263, 277, 283, 305, 323, 349, 354-\>359, 391, 393, 397, 399, 401, 403, 438, 460-485, 501, 508, 528, 565, 571, 634-\>644, 656, 768, 782-784, 786, 839-842, 851-855, 922, 946-\>949 |
| iduedu/graph/edits.py                                 |      483 |       26 |      206 |       25 |     92% |103, 168-\>165, 248, 328-\>331, 381, 399, 401, 417-418, 422-423, 439-\>437, 451-452, 456-457, 460-\>462, 464, 482-483, 502, 541-\>540, 544, 576, 580-582, 591, 638, 692-\>703, 717, 731 |
| iduedu/graph/elevation.py                             |      238 |       15 |       68 |       11 |     90% |41-44, 48, 59, 61-\>63, 85, 102, 130, 187, 292-293, 349, 378, 382 |
| iduedu/graph/flows.py                                 |       49 |        1 |       18 |        1 |     97% |       117 |
| iduedu/graph/gaps.py                                  |      115 |        3 |       36 |        4 |     95% |156-\>159, 163, 174, 176 |
| iduedu/graph/graph\_inputs.py                         |      156 |       22 |       88 |       22 |     82% |49, 65, 67, 72, 74, 114, 171, 173, 175, 183, 207, 209, 212, 214, 218, 222, 224, 226, 229, 233, 239, 241 |
| iduedu/graph/io.py                                    |      182 |       22 |       68 |       11 |     84% |49-50, 86, 139-140, 203-204, 206-\>209, 242, 248, 253, 255, 264, 305-\>304, 312-\>311, 330, 333-334, 338-344 |
| iduedu/graph/layers.py                                |       16 |        0 |        4 |        0 |    100% |           |
| iduedu/graph/nx\_utils.py                             |      175 |       21 |       54 |       14 |     83% |34, 86-87, 92-\>95, 99-\>101, 122-\>127, 125-126, 127-\>121, 130-131, 154-159, 165-166, 198-199, 230-\>239, 281, 290, 295, 297-\>300, 302-\>315, 317 |
| iduedu/graph/passengers.py                            |       64 |        1 |       10 |        2 |     96% |121-\>138, 141 |
| iduedu/graph/point\_to\_point.py                      |       90 |        1 |       38 |        1 |     98% |       289 |
| iduedu/graph/routes.py                                |      134 |        8 |       56 |       10 |     91% |53, 57, 93, 100, 104-\>106, 134-\>133, 146-147, 203-204, 232-\>236, 237-\>241 |
| iduedu/graph/routing.py                               |      547 |       14 |      230 |       18 |     96% |178, 193, 197, 201, 225, 232, 234, 236, 288, 332, 390-\>387, 396, 411-\>413, 501, 515-\>517, 917-\>920, 1387, 1389 |
| iduedu/graph/routing\_result.py                       |      249 |        6 |       82 |        3 |     97% |19, 29, 47-49, 246 |
| iduedu/graph/segments.py                              |       30 |        1 |        4 |        1 |     94% |        63 |
| iduedu/graph/shortest\_paths.py                       |       64 |        8 |       34 |        8 |     84% |52, 54, 56, 61-62, 71, 75, 77, 102-\>101 |
| iduedu/graph/simplify.py                              |      124 |        3 |       32 |        3 |     96% |25, 48, 110 |
| iduedu/graph/stats.py                                 |      304 |       10 |       74 |       15 |     93% |33-\>36, 46, 54, 71, 90, 197, 261, 273-\>278, 302-\>314, 310-\>312, 358, 391, 417, 423-\>429, 568 |
| iduedu/graph/steiner.py                               |      117 |        4 |       40 |        4 |     95% |101, 103, 142, 165 |
| iduedu/graph/street\_appeal.py                        |       64 |        2 |       24 |        3 |     92% |27-28, 80-\>90, 130-\>135 |
| iduedu/graph/timetable.py                             |       49 |        1 |       28 |        1 |     97% |        41 |
| iduedu/graph/timetable\_routing.py                    |      268 |       10 |       94 |       11 |     94% |64, 88, 127-128, 212, 305, 540, 555, 565, 577, 592-\>594 |
| iduedu/graph/traffic.py                               |      198 |        5 |       64 |        9 |     95% |86, 176, 183, 204-\>206, 208-\>214, 212-\>214, 221-\>233, 292, 329 |
| iduedu/graph/transformers.py                          |      170 |       16 |       58 |       18 |     84% |59, 110, 128-\>136, 132-135, 151, 193, 195, 197, 200, 213, 215, 218-219, 236-\>239, 307-\>318, 339-\>365, 342, 358-\>365, 360-\>363 |
| iduedu/graph/trips.py                                 |      196 |        1 |       52 |        1 |     99% |       129 |
| iduedu/graph/turns.py                                 |      222 |        6 |       44 |        6 |     95% |38, 62, 194, 196, 235, 291 |
| iduedu/graph/urban\_graph.py                          |      318 |       25 |       40 |        8 |     91% |20, 194, 220-\>222, 316, 426-428, 437-439, 473-475, 480-482, 501, 970-972, 989-991, 1020, 1150, 1175, 1223-1225, 1235-1237, 1381-1383 |
| iduedu/graph/validation.py                            |      144 |       18 |       80 |       15 |     84% |41, 43, 61, 71-73, 89, 95, 97, 102, 104, 115, 132, 164-165, 177-\>174, 200-201, 213 |
| iduedu/graph/within.py                                |      110 |        7 |       36 |        5 |     92% |34, 65, 81, 85, 176-177, 210 |
| iduedu/graph\_builders/\_\_init\_\_.py                |        0 |        0 |        0 |        0 |    100% |           |
| iduedu/graph\_builders/bike\_builders.py              |      118 |        5 |       26 |        2 |     95% |201-202, 229-230, 265 |
| iduedu/graph\_builders/drive\_walk\_builders.py       |      214 |        5 |       60 |        6 |     96% |47, 112, 189, 335-\>345, 356, 365 |
| iduedu/graph\_builders/gtfs\_builders.py              |      674 |       58 |      268 |       54 |     88% |74, 76, 83, 90, 92-94, 97, 101-102, 104, 113-114, 124-125, 127-\>129, 129-\>131, 143-\>145, 181-\>183, 202, 300, 324, 336, 357-361, 367, 438, 461, 470-471, 513-514, 521, 537-\>548, 550, 554-555, 570, 580, 586, 598, 609, 669, 685-\>688, 727, 776, 779-\>777, 781, 788, 806, 851, 914-\>925, 944-\>947, 949, 1018-\>1020, 1022, 1039, 1064, 1140, 1142, 1152, 1156, 1176-1178, 1193-1194 |
| iduedu/graph\_builders/headway\_model.py              |      166 |        4 |       42 |        4 |     96% |40, 115, 198, 204 |
| iduedu/graph\_builders/intermodal\_builders.py        |      163 |        9 |       58 |        7 |     93% |33, 36, 75, 115, 178-179, 309, 328-329 |
| iduedu/graph\_builders/osm\_timetable.py              |      149 |        1 |       60 |        3 |     98% |130-\>125, 184, 240-\>244 |
| iduedu/graph\_builders/public\_transport\_builders.py |      352 |        9 |      142 |       12 |     96% |64-\>63, 80, 92, 97-98, 149, 159-\>158, 184, 232, 307, 435, 639-\>648, 643-\>645, 645-\>648 |
| iduedu/graph\_builders/street\_builders.py            |      149 |        8 |       42 |        7 |     91% |93-\>95, 107-\>109, 179, 199-203, 209-\>211, 231, 304 |
| iduedu/graph\_builders/walk\_drive\_builders.py       |       62 |        3 |       18 |        3 |     92% |88, 112, 124 |
| iduedu/gtfs/\_\_init\_\_.py                           |        3 |        0 |        0 |        0 |    100% |           |
| iduedu/gtfs/merge.py                                  |      203 |       16 |      100 |       12 |     90% |48, 121-\>123, 166, 211, 235-245, 250-\>252, 259, 262, 322, 355-359, 431, 438 |
| iduedu/gtfs/reader.py                                 |       56 |        6 |       22 |        4 |     87% |53, 56, 59, 78-79, 113 |
| iduedu/gtfs/service\_days.py                          |      144 |       19 |       52 |        9 |     85% |70, 82, 97, 122-141, 161, 172, 189, 215, 218 |
| iduedu/gtfs/validation.py                             |       57 |        5 |       30 |        5 |     89% |43, 49, 57, 59, 65 |
| iduedu/osm\_pbf/\_\_init\_\_.py                       |        5 |        0 |        0 |        0 |    100% |           |
| iduedu/osm\_pbf/download.py                           |      148 |       31 |       46 |       10 |     76% |80-83, 120-125, 133-134, 136-137, 152-154, 163-166, 204, 209-210, 213-215, 263, 265-\>272, 268, 270-271, 280 |
| iduedu/osm\_pbf/extract.py                            |      165 |       12 |       84 |        9 |     88% |71-\>68, 176, 181, 185-\>190, 191, 239-242, 248-\>247, 268, 277-280 |
| iduedu/osm\_pbf/filters.py                            |      138 |        9 |       50 |        6 |     92% |82, 103, 109, 114, 121, 133-135, 195 |
| iduedu/osm\_pbf/reader.py                             |      372 |       16 |      122 |       17 |     93% |92-95, 124, 133, 190-\>204, 195-\>197, 201-\>203, 221-\>223, 246-\>248, 272, 294, 373-377, 384-\>389, 441, 456-\>455, 465-\>464, 527, 549-\>547, 580, 590-591 |
| iduedu/overpass/\_\_init\_\_.py                       |        0 |        0 |        0 |        0 |    100% |           |
| iduedu/overpass/cache.py                              |       57 |        4 |       10 |        2 |     91% |63, 68-69, 86 |
| iduedu/overpass/downloaders.py                        |      272 |       51 |       98 |       10 |     80% |118-122, 137-166, 180-\>182, 182-\>185, 229-238, 275, 395, 402, 507, 526, 577, 582-607 |
| iduedu/overpass/features.py                           |      147 |        3 |       62 |        4 |     97% |134, 139-\>141, 158, 233 |
| iduedu/overpass/parsers.py                            |      539 |       32 |      214 |       22 |     92% |78, 233-234, 256, 264, 296, 311-\>305, 382-384, 411, 490-491, 515-\>520, 521-\>526, 608, 631, 769-770, 817, 846-847, 877-878, 887-\>885, 897-\>896, 925-927, 930, 945, 948-949, 954, 958, 961-962 |
| **TOTAL**                                             | **11513** |  **725** | **4100** |  **531** | **91%** |           |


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