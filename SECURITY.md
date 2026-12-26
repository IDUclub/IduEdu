# Security Policy

## Supported versions

Security fixes go into the latest release of IduEdu. Please upgrade before reporting:

```bash
pip install -U iduedu
```

## Reporting a vulnerability

Do not open a public issue. Write to ddonnyy@itmo.ru with the affected version, a description, and steps or code to
reproduce the problem. We aim to reply within 7 days and to publish a fix and an advisory once the issue is confirmed.

IduEdu processes data locally and runs no network services; it downloads OpenStreetMap data from the Overpass API and
Geofabrik. Relevant reports include, for example, crashes or memory errors in the compiled Rust extension
(`iduedu._rust`) on crafted `.osm.pbf`, GTFS or `.urbangraph` files, and problems in the published wheels or the release
pipeline.
