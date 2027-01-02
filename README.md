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
| iduedu/constants/transport\_specs.py                  |      125 |        2 |       54 |        2 |     98% |  109, 122 |
| iduedu/example\_data.py                               |       59 |        0 |       18 |        0 |    100% |           |
| iduedu/graph/\_\_init\_\_.py                          |       23 |        0 |        0 |        0 |    100% |           |
| iduedu/graph/adapters.py                              |      122 |       12 |       40 |        6 |     89% |16, 110, 124, 128-129, 138-139, 164-171 |
| iduedu/graph/adjacency.py                             |       47 |        3 |       18 |        3 |     91% |14, 86, 107 |
| iduedu/graph/aggregations.py                          |      140 |        2 |       34 |        2 |     98% |  442, 447 |
| iduedu/graph/centrality.py                            |      163 |        2 |       58 |        3 |     98% |153, 274-\>276, 294 |
| iduedu/graph/components.py                            |       84 |       11 |       20 |        5 |     85% |15, 106-112, 129, 134-140, 275 |
| iduedu/graph/edit\_crossings.py                       |      665 |       22 |      284 |       20 |     95% |97-\>exit, 203, 446-448, 464, 467-\>454, 482, 484, 486-487, 498, 507-\>exit, 588, 614, 636-\>635, 667, 695, 697, 705, 742-743, 749, 778-780 |
| iduedu/graph/editors.py                               |      535 |       78 |      226 |       45 |     81% |85, 87, 89, 91, 96, 98, 107, 109, 111, 116, 122, 124, 129, 131, 180, 182, 274, 284-287, 301, 307, 337, 355, 389, 394-\>399, 440, 442, 446, 448, 450, 452, 487, 509-534, 550, 557, 577, 614, 620, 683-\>693, 705, 827, 841-843, 845, 899-902, 911-915, 991, 1015-\>1018 |
| iduedu/graph/edits.py                                 |      483 |       26 |      206 |       25 |     92% |114, 179-\>176, 271, 351-\>354, 404, 422, 424, 440-441, 445-446, 462-\>460, 474-475, 479-480, 483-\>485, 487, 505-506, 525, 564-\>563, 567, 599, 603-605, 614, 661, 715-\>726, 740, 754 |
| iduedu/graph/elevation.py                             |      238 |       14 |       68 |       10 |     91% |41-44, 48, 59, 61-\>63, 85, 102, 187, 305-306, 371, 400, 404 |
| iduedu/graph/flows.py                                 |       49 |        1 |       18 |        1 |     97% |       136 |
| iduedu/graph/gaps.py                                  |      115 |        3 |       36 |        4 |     95% |175-\>178, 182, 193, 195 |
| iduedu/graph/graph\_inputs.py                         |      156 |       22 |       88 |       22 |     82% |49, 65, 67, 72, 74, 124, 189, 191, 193, 201, 225, 227, 230, 232, 236, 240, 242, 244, 247, 251, 257, 259 |
| iduedu/graph/io.py                                    |      182 |       22 |       68 |       11 |     84% |49-50, 93, 146-147, 218-219, 221-\>224, 257, 263, 268, 270, 279, 320-\>319, 327-\>326, 345, 348-349, 353-359 |
| iduedu/graph/layers.py                                |       16 |        0 |        4 |        0 |    100% |           |
| iduedu/graph/nx\_utils.py                             |      175 |       16 |       54 |       12 |     88% |101-102, 107-\>110, 114-\>116, 145-\>150, 148-149, 150-\>144, 153-154, 186-\>185, 189-190, 196-197, 235-236, 267-\>276, 326, 335, 340, 342-\>345, 362 |
| iduedu/graph/passengers.py                            |       64 |        1 |       10 |        2 |     96% |121-\>138, 141 |
| iduedu/graph/point\_to\_point.py                      |       90 |        1 |       38 |        1 |     98% |       327 |
| iduedu/graph/routes.py                                |      134 |        8 |       56 |       10 |     91% |53, 57, 93, 100, 104-\>106, 134-\>133, 146-147, 222-223, 263-\>267, 268-\>272 |
| iduedu/graph/routing.py                               |      547 |       14 |      230 |       18 |     96% |178, 193, 197, 201, 225, 232, 234, 236, 288, 332, 390-\>387, 396, 411-\>413, 501, 515-\>517, 943-\>946, 1436, 1438 |
| iduedu/graph/routing\_result.py                       |      249 |        6 |       82 |        3 |     97% |19, 29, 47-49, 246 |
| iduedu/graph/segments.py                              |       30 |        1 |        4 |        1 |     94% |        70 |
| iduedu/graph/shortest\_paths.py                       |       64 |        8 |       34 |        8 |     84% |65, 67, 69, 74-75, 84, 88, 90, 115-\>114 |
| iduedu/graph/simplify.py                              |      124 |        3 |       32 |        3 |     96% |25, 48, 117 |
| iduedu/graph/stats.py                                 |      304 |       10 |       74 |       15 |     93% |33-\>36, 46, 54, 71, 104, 222, 286, 298-\>303, 327-\>339, 335-\>337, 393, 426, 464, 470-\>476, 637 |
| iduedu/graph/steiner.py                               |      117 |        4 |       40 |        4 |     95% |113, 115, 154, 187 |
| iduedu/graph/street\_appeal.py                        |       64 |        2 |       24 |        2 |     93% |27-28, 89-\>99 |
| iduedu/graph/timetable.py                             |       49 |        1 |       28 |        1 |     97% |        41 |
| iduedu/graph/timetable\_routing.py                    |      268 |       10 |       94 |       11 |     94% |64, 88, 127-128, 212, 305, 540, 555, 565, 577, 592-\>594 |
| iduedu/graph/traffic.py                               |      198 |        5 |       64 |        9 |     95% |96, 186, 193, 214-\>216, 218-\>224, 222-\>224, 231-\>243, 311, 348 |
| iduedu/graph/transformers.py                          |      170 |       16 |       58 |       18 |     84% |66, 124, 142-\>150, 146-149, 172, 221, 223, 225, 228, 241, 243, 246-247, 264-\>267, 342-\>353, 374-\>400, 377, 393-\>400, 395-\>398 |
| iduedu/graph/trips.py                                 |      196 |        1 |       52 |        1 |     99% |       162 |
| iduedu/graph/turns.py                                 |      222 |        6 |       44 |        6 |     95% |38, 62, 194, 196, 235, 291 |
| iduedu/graph/urban\_graph.py                          |      318 |        3 |       40 |        4 |     98% |20, 208, 242-\>244, 368 |
| iduedu/graph/validation.py                            |      144 |       18 |       80 |       15 |     84% |41, 43, 61, 71-73, 89, 95, 97, 102, 104, 115, 132, 164-165, 177-\>174, 200-201, 213 |
| iduedu/graph/within.py                                |      110 |        7 |       36 |        5 |     92% |34, 65, 81, 85, 176-177, 210 |
| iduedu/graph\_builders/\_\_init\_\_.py                |        0 |        0 |        0 |        0 |    100% |           |
| iduedu/graph\_builders/bike\_builders.py              |      118 |        4 |       26 |        1 |     97% |207-208, 235-236 |
| iduedu/graph\_builders/drive\_walk\_builders.py       |      214 |        5 |       60 |        6 |     96% |47, 112, 189, 340-\>350, 361, 370 |
| iduedu/graph\_builders/gtfs\_builders.py              |      674 |       58 |      268 |       54 |     88% |74, 76, 83, 90, 92-94, 97, 101-102, 104, 113-114, 124-125, 127-\>129, 129-\>131, 143-\>145, 181-\>183, 202, 300, 324, 336, 357-361, 367, 438, 461, 470-471, 513-514, 521, 537-\>548, 550, 554-555, 570, 580, 586, 598, 609, 669, 685-\>688, 727, 776, 779-\>777, 781, 788, 806, 851, 914-\>925, 944-\>947, 949, 1018-\>1020, 1022, 1039, 1064, 1146, 1148, 1158, 1162, 1182-1184, 1199-1200 |
| iduedu/graph\_builders/headway\_model.py              |      166 |        4 |       42 |        4 |     96% |40, 115, 198, 204 |
| iduedu/graph\_builders/intermodal\_builders.py        |      163 |        9 |       58 |        7 |     93% |33, 36, 75, 123, 186-187, 323, 342-343 |
| iduedu/graph\_builders/osm\_timetable.py              |      149 |        1 |       60 |        3 |     98% |130-\>125, 193, 249-\>253 |
| iduedu/graph\_builders/public\_transport\_builders.py |      352 |        9 |      142 |       12 |     96% |64-\>63, 80, 92, 97-98, 149, 159-\>158, 184, 232, 307, 435, 639-\>648, 643-\>645, 645-\>648 |
| iduedu/graph\_builders/street\_builders.py            |      149 |        8 |       42 |        7 |     91% |93-\>95, 107-\>109, 185, 205-209, 215-\>217, 237, 317 |
| iduedu/graph\_builders/walk\_drive\_builders.py       |       62 |        3 |       18 |        3 |     92% |96, 120, 132 |
| iduedu/gtfs/\_\_init\_\_.py                           |        3 |        0 |        0 |        0 |    100% |           |
| iduedu/gtfs/merge.py                                  |      203 |       16 |      100 |       11 |     90% |48, 166, 211, 235-245, 250-\>252, 259, 262, 328, 361-365, 443, 450 |
| iduedu/gtfs/reader.py                                 |       56 |        6 |       22 |        4 |     87% |68, 71, 74, 93-94, 134 |
| iduedu/gtfs/service\_days.py                          |      144 |       19 |       52 |        9 |     85% |70, 82, 97, 122-141, 161, 172, 189, 215, 218 |
| iduedu/gtfs/validation.py                             |       57 |        5 |       30 |        5 |     89% |53, 59, 75, 77, 83 |
| iduedu/osm\_pbf/\_\_init\_\_.py                       |        5 |        0 |        0 |        0 |    100% |           |
| iduedu/osm\_pbf/download.py                           |      148 |       31 |       46 |       10 |     76% |86-89, 132-137, 145-146, 148-149, 164-166, 175-178, 221, 226-227, 230-232, 286, 288-\>295, 291, 293-294, 303 |
| iduedu/osm\_pbf/extract.py                            |      165 |        4 |       84 |        8 |     95% |184, 189, 193-\>198, 199, 249-\>248, 256-\>255, 276, 287-\>286 |
| iduedu/osm\_pbf/filters.py                            |      138 |        9 |       50 |        6 |     92% |98, 119, 125, 130, 137, 149-151, 217 |
| iduedu/osm\_pbf/reader.py                             |      372 |       16 |      122 |       17 |     93% |98-101, 130, 139, 196-\>210, 201-\>203, 207-\>209, 227-\>229, 252-\>254, 284, 306, 385-389, 396-\>401, 453, 468-\>467, 477-\>476, 539, 561-\>559, 592, 602-603 |
| iduedu/overpass/\_\_init\_\_.py                       |        0 |        0 |        0 |        0 |    100% |           |
| iduedu/overpass/cache.py                              |       57 |        4 |       10 |        2 |     91% |63, 68-69, 86 |
| iduedu/overpass/downloaders.py                        |      272 |       50 |       98 |        9 |     81% |118-122, 137-166, 180-\>182, 182-\>185, 229-238, 275, 396, 403, 508, 578, 583-608 |
| iduedu/overpass/features.py                           |      147 |        3 |       62 |        4 |     97% |134, 139-\>141, 158, 233 |
| iduedu/overpass/parsers.py                            |      539 |       32 |      214 |       22 |     92% |78, 233-234, 256, 264, 296, 311-\>305, 382-384, 411, 490-491, 515-\>520, 521-\>526, 608, 631, 769-770, 817, 846-847, 877-878, 887-\>885, 897-\>896, 925-927, 930, 945, 948-949, 954, 958, 961-962 |
| **TOTAL**                                             | **11513** |  **680** | **4100** |  **517** | **92%** |           |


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