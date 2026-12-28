# IduEdu

[README in English](https://github.com/IDUclub/IduEdu/blob/main/README.md)

[![Стиль кода Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Версия на PyPI](https://img.shields.io/pypi/v/iduedu.svg)](https://pypi.org/project/iduedu/)
[![Тесты и покрытие](https://github.com/IDUclub/IduEdu/actions/workflows/quality.yml/badge.svg)](https://github.com/IDUclub/IduEdu/actions/workflows/quality.yml)
[![Покрытие кода](https://raw.githubusercontent.com/IDUclub/IduEdu/python-coverage-comment-action-data/badge.svg)](https://github.com/IDUclub/IduEdu/tree/python-coverage-comment-action-data)
[![Лицензия](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![Документация](https://img.shields.io/badge/docs-latest-4aa0d5?logo=readthedocs)](https://iduclub.github.io/IduEdu/ru/)
[![GitHub](https://img.shields.io/badge/GitHub-IDUclub%2FIduEdu-181717?logo=github)](https://github.com/IDUclub/IduEdu)

<p align="center">
<img src="https://raw.githubusercontent.com/IDUclub/IduEdu/main/docs/_static/iduedu_header.svg" alt="Логотип IduEdu" width="100%">
</p>

**IduEdu** — библиотека Python с открытым исходным кодом для построения и анализа мультимодальных городских сетей.
Она читает данные OpenStreetMap через Overpass API или из локального файла `.osm.pbf`, а также расписания
в формате GTFS Schedule. Библиотека строит графы пешеходной, автомобильной и велосипедной сети, графы
общественного транспорта и интермодальные графы. Объект `UrbanGraph` хранит узлы и рёбра в таблицах GeoDataFrame
с геометрией, системой координат и временем в пути. Маршруты, матрицы, показатели доступности и центральности
рассчитывает скомпилированное ядро на Rust.

Начните с [первых шагов](https://iduclub.github.io/IduEdu/ru/start.html) или
[документации](https://iduclub.github.io/IduEdu/ru/). ИИ-ассистентам пригодится
[llms.txt](https://iduclub.github.io/IduEdu/llms.txt).

<p align="center">
<a href="https://iduclub.github.io/IduEdu/ru/"><img src="https://raw.githubusercontent.com/IDUclub/IduEdu/main/docs/home/travel.webp" alt="Улицы окрашены по времени пути пешком и на общественном транспорте" width="49%"></a>
<a href="https://iduclub.github.io/IduEdu/ru/"><img src="https://raw.githubusercontent.com/IDUclub/IduEdu/main/docs/home/bridge.webp" alt="Улицы в 20 минутах пешком до и после появления нового моста" width="49%"></a>
</p>
<p align="center">Слева: время пути от чёрной точки пешком и на общественном транспорте. Справа: куда можно дойти за 20 минут (синий) и что добавит новый мост (оранжевый).</p>

## Возможности

| Задача | Функции | Руководство |
| --- | --- | --- |
| Данные OSM из Overpass или файла Geofabrik `.osm.pbf`, обрезанного по границе территории | `use_pbf`, `download_osm_pbf`, `split_by_polygons` | [Источники данных](https://iduclub.github.io/IduEdu/ru/building/sources.html) |
| Поиск объектов, зданий и типов землепользования по тегам OSM | `get_osm_features` | [Объекты OSM](https://iduclub.github.io/IduEdu/ru/building/features.html) |
| Пешеходные, автомобильные и велосипедные графы с сохранёнными тегами OSM и оценкой стресса для велосипедистов | `get_walk_graph`, `get_drive_graph`, `get_bike_graph` | [Графы улиц](https://iduclub.github.io/IduEdu/ru/building/streets.html) |
| Общественный транспорт по маршрутам OSM, время проезда по модели скорости для каждого вида транспорта | `get_public_transport_graph`, `TransportRegistry` | [Общественный транспорт](https://iduclub.github.io/IduEdu/ru/building/public_transport.html) |
| Общественный транспорт по данным GTFS, время ожидания по расписанию и объединение нескольких наборов данных | `get_gtfs_public_transport_graph`, `merge_gtfs_feeds` | [GTFS](https://iduclub.github.io/IduEdu/ru/building/gtfs.html) |
| Пешеходная и автомобильная сети в одном графе с учётом времени подхода к машине и парковки | `get_walk_drive_graph`, `join_walk_drive_graph` | [Графы улиц](https://iduclub.github.io/IduEdu/ru/building/streets.html) |
| Пешеходная сеть и общественный транспорт в одном графе | `get_intermodal_graph`, `join_pt_walk_graph` | [Интермодальные графы](https://iduclub.github.io/IduEdu/ru/building/intermodal.html) |
| Таблицы узлов и рёбер, проверка данных, архивы `.urbangraph`, преобразование в формат NetworkX и обратно | `UrbanGraph`, `read_urban_graph` | [Модель UrbanGraph](https://iduclub.github.io/IduEdu/ru/graph/urban_graph.html) |
| Обрезка, объединение, компоненты связности, добавление мостов и перекрёстков в сценариях, поиск разрывов пешеходной сети, привязка объектов к рёбрам | `clip_urban_graph`, `resolve_graph_edits`, `find_network_gaps` | [Операции с графом](https://iduclub.github.io/IduEdu/ru/graph/operations.html) |
| Стоимость и маршруты от нескольких исходных узлов, матрицы корреспонденций | `od_matrix`, `single_source_dijkstra` | [Кратчайшие пути](https://iduclub.github.io/IduEdu/ru/routing/shortest_paths.html) |
| Маршрут между двумя точками двунаправленным поиском, A* или ALT, альтернативные маршруты и k кратчайших путей | `shortest_path`, `k_shortest_paths` | [Маршруты между двумя точками](https://iduclub.github.io/IduEdu/ru/routing/point_to_point.html) |
| Маршруты по расписаниям GTFS или OSM с заданным временем отправления, сроком прибытия или усреднением по интервалу | `generate_timetable`, параметры `departure_time` и `arrival_time` функций маршрутизации | [Маршрутизация по расписанию](https://iduclub.github.io/IduEdu/ru/routing/timetable.html) |
| Протяжённость сети, плотность, перекрёстки и прямолинейность маршрутов по территории или по зонам | `graph_stats`, `local_stats` | [Статистика](https://iduclub.github.io/IduEdu/ru/analysis/statistics.html) |
| Ближайшие объекты, суммы и разнообразие объектов в пределах заданной стоимости пути | `aggregate_objects`, `nearest_objects` | [Анализ объектов](https://iduclub.github.io/IduEdu/ru/analysis/objects.html) |
| Охват, центральность по близости и посредничеству, гравитационная центральность | `centrality`, `edge_betweenness` | [Центральность](https://iduclub.github.io/IduEdu/ru/analysis/centrality.html) |
| Распределение поездок по пунктам назначения и подсчёт потока на рёбрах | `assign_flows` | [Потоки](https://iduclub.github.io/IduEdu/ru/analysis/flows.html) |
| Реалистичные прогулки: цена поворотов и дворов, несколько маршрутов на поездку | `turn_cost`, `find_courtyards`, `route_spread` | [Реалистичные прогулки](https://iduclub.github.io/IduEdu/ru/analysis/realistic_walks.html) |
| Пешеходы, автомобили с заторами и пассажиры в каждом рейсе по часам из таблицы поездок | `assign_trips`, `assign_traffic` | [Поездки по часам](https://iduclub.github.io/IduEdu/ru/analysis/trips.html) |
| Высоты, уклоны и время пути с поправкой на уклон | `add_elevation`, `apply_grade_speed` | [Рельеф](https://iduclub.github.io/IduEdu/ru/analysis/elevation.html) |

Для каждой темы есть [блокнот с примером](https://iduclub.github.io/IduEdu/ru/examples/index.html), который можно
открыть в Google Colab. Все функции собраны в [справочнике API](https://iduclub.github.io/IduEdu/ru/api.html).

## Производительность

IduEdu сравнили с распространёнными инструментами Python на одинаковых исходных данных. Графы улиц строятся
**в 5–16 раз быстрее, чем в OSMnx**, и **в 2–19 раз быстрее, чем в Pyrosm**. При построении графов улиц
используется **в 7–24 раза меньше памяти**. Матрицы корреспонденций рассчитываются **в 3–25 раз быстрее,
чем в NetworKit**, и значительно быстрее, чем в igraph или rustworkx. Графы общественного транспорта из GTFS
строятся **в 3,5–7 раз быстрее, чем в peartree**, и используют в 1,6–2,7 раза меньше памяти.

![Сравнение IduEdu с распространёнными инструментами Python](https://raw.githubusercontent.com/IDUclub/IduEdu/assets/performance_summary.png)

Методика сравнения, таблицы по городам и графики приведены на
[странице производительности](https://iduclub.github.io/IduEdu/ru/performance.html).

## Установка

```bash
pip install iduedu
```

Поддерживаются Python 3.11–3.14, Linux, macOS и Windows. Пакеты wheel содержат скомпилированное ядро.
Для сборки из исходников нужен Rust 1.82 или новее. Дополнительные зависимости можно установить через
`iduedu[io]` для архивов `.urbangraph`, `iduedu[elevation]` для растров высот и `iduedu[examples]` для блокнотов
с примерами. NetworkX требуется только для преобразования графов. Изменения для пользователей версии 2.x описаны
в [руководстве по переходу на 3.0](https://iduclub.github.io/IduEdu/ru/upgrading.html).

## Быстрый старт

Готовый граф пешеходной сети и общественного транспорта для одного района можно загрузить без Overpass.

```python
import iduedu

graph = iduedu.load_example("graph")
nodes = graph.nodes_gdf.index
minutes, route = graph.shortest_path(nodes[0], nodes[-1])
```

Для своей территории постройте граф из файла Geofabrik. В расчёте матрицы передайте свои GeoDataFrame
со зданиями и школами в переменных `buildings` и `schools`.

```python
import iduedu
from iduedu import get_4326_boundary, get_intermodal_graph

# Район Васильевского острова в Санкт-Петербурге (отношение OSM 1114252)
with iduedu.use_pbf(osm_id=1114252, region="northwestern-fed-district"):
    boundary = get_4326_boundary(osm_id=1114252)
    graph = get_intermodal_graph(territory=boundary, clip_by_territory=True)

graph.nodes_gdf, graph.edges_gdf  # У рёбер есть u, v, geometry, length_meter и time_min

nodes = graph.nodes_gdf.index
cost, route = graph.shortest_path(nodes[0], nodes[-1], weight="time_min")  # Минуты и ID узлов
edges = graph.path_to_edges(route)  # Геометрия рёбер маршрута

matrix = graph.od_matrix(gdf_origins=buildings, gdf_destinations=schools, cutoff=30)  # Привязка к узлам
```

Без блока `with` те же вызовы обращаются к Overpass API. Для данных GTFS используйте
`get_gtfs_public_transport_graph("feed.zip", service_date=..., start_time=..., end_time=...)`.
Адрес Overpass, кэш ответов, дата исторического среза OSM и список сохраняемых тегов задаются в глобальном
объекте `config`. Подробнее см. в [руководстве по настройке](https://iduclub.github.io/IduEdu/ru/configuration.html).

### Что изменит новый пешеходный мост?

```python
import geopandas as gpd
import iduedu
from shapely.geometry import LineString

walk = iduedu.load_example("walk")
ends = [(345009, 6647144), (344970, 6647131)]  # метры, через воду
bridge = gpd.GeoDataFrame({"bridge": ["yes"]}, geometry=[LineString(ends)], crs=walk.crs)

changes, report = iduedu.resolve_graph_edits(walk, iduedu.GraphEdits(add=bridge), speed_kmh=5)
after = iduedu.apply_urban_graph_changes(walk, changes)

banks = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*zip(*ends)), crs=walk.crs)
for graph in (walk, after):
    start, end = iduedu.nearest_nodes(graph, banks)
    print(graph.shortest_path(start, end)[0])  # 19,5 минуты до и 0,5 после
```

В `report` собраны места, которые стоит проверить на карте: линия не доходит до улицы, пересекает магистраль или
повторяет улицу. Уровни, перекрёстки и предупреждения описаны на странице
[Операции с графом](https://iduclub.github.io/IduEdu/ru/graph/operations.html).

## Разработка

```bash
uv sync --all-groups   # Собирает расширение на Rust
make test              # Модульные тесты без обращений к сети
make lint
make docs
```

В [CONTRIBUTING.md](https://github.com/IDUclub/IduEdu/blob/main/CONTRIBUTING.md) описаны тестирование,
Conventional Commits и порядок выпуска версий.

## Контакты

- [НЦКР](https://actcognitive.org/) — Национальный центр когнитивных разработок
- [ИДУ](https://idu.itmo.ru/) — Институт дизайна и урбанистики
- [Наталья Чичкова](https://t.me/nancy_nat) — руководитель проекта
- [Данила Олейников (Donny)](https://t.me/ddonny_dd) — ведущий разработчик

## Благодарности

Работа выполнена при финансовой поддержке Фонда поддержки проектов Национальной технологической инициативы
в рамках реализации дорожной карты развития высокотехнологичного направления «Искусственный интеллект»
на период до 2030 года (договор № 70-2021-00187).

## Лицензия

IduEdu распространяется по лицензии BSD 3-Clause. Полный текст приведён в
[LICENSE.txt](https://github.com/IDUclub/IduEdu/blob/main/LICENSE.txt).

## Как цитировать IduEdu

Если вы используете IduEdu в исследовании, пожалуйста, укажите библиотеку в списке литературы.
Данные для цитирования хранятся в [`CITATION.cff`](https://github.com/IDUclub/IduEdu/blob/main/CITATION.cff).
На GitHub ссылка **Cite this repository** в боковой панели позволяет скопировать запись в формате APA или BibTeX.
Публикации с описанием IduEdu будут перечислены ниже.

## Публикации

_Список готовится._
