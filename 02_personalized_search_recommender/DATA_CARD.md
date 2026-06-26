# Data Card — Item Catalog

## Schema

| Field | Type | Description |
|---|---|---|
| item_id | string | Unique identifier |
| title | string | Item title |
| item_type | enum | paper, job, internship, dataset, repo, course, cfp |
| description | string | Full text description |
| tags | string/list | Comma-separated or list of tags |
| url | string | External link |

## Source

`data/sample/items.json` — synthetic sample catalog for development.

## Privacy

Do not commit scraped personal data or proprietary job feeds without license.
