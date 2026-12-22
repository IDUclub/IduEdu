# Test data

`osm_1114252.osm.pbf`: Vasilyevsky Island, Saint Petersburg (OSM relation 1114252), cut out of the Geofabrik extract
`northwestern-fed-district` of November 2026. The network tests read it when Overpass does not answer, or always with
`--osm-source=pbf`. To renew it, copy the file whose path this returns:

```python
iduedu.download_osm_pbf(osm_id=1114252, region="northwestern-fed-district", update=True, overwrite=True)
```

© OpenStreetMap contributors, available under the [Open Database Licence](https://opendatacommons.org/licenses/odbl/).
