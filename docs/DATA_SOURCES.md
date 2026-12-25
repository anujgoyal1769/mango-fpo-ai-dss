# Dataset Documentation — V2

## 1. Market Price Data

Upstream government data source:
AGMARKNET / Data.gov.in

Archived datasets:

- https://github.com/kunal-rajput-317/mandi-data
- https://github.com/BatMan0100/agricast

The project uses archived historical agricultural
market observations for forecasting experiments.

Prices are expressed in INR per quintal.

Forecast origin: 29 July 2026.

V2 forecast snapshot coverage:
- 181 market-variety combinations
- 167 markets
- 16 varieties
- 17 states

The application does not provide verified live prices.

Exact archive acquisition dates and upstream data
redistribution terms require separate verification.

## 2. Mango Ripeness Image Dataset

Title:
Mango Ripeness and Quality Image Dataset
from Rajshahi, Bangladesh

Authors:
Hridoy Saha, Md Mahinur Rahman Mahin,
and Md Didarul Islam.

Repository: Mendeley Data

DOI: 10.17632/zm96zbb9fm.1

URL: https://doi.org/10.17632/zm96zbb9fm.1

Version: 1
Publication date: 26 November 2026
License: CC BY 4.0

### Original Dataset Distribution

| Class | Images |
|---|---:|
| Unripe | 986 |
| Semi Ripe | 625 |
| Fully Ripe | 450 |
| Over Ripe | 303 |
| Rotten | 85 |
| Total | 2449 |

### Experimental Dataset

After dataset auditing and duplicate handling,
2448 images were retained across fixed splits.

| Split | Images |
|---|---:|
| Training | 1712 |
| Validation | 369 |
| Test | 367 |
| Total | 2448 |

## 3. Non-Mango Image Screening Dataset

Source: COCO 2017

Website: https://cocodataset.org/

Terms: https://cocodataset.org/dataset/termsofuse.htm

180 candidate images were downloaded and reviewed.

12 ambiguous candidates were excluded.

| Split | Accepted Negative Images |
|---|---:|
| Training | 112 |
| Validation | 28 |
| Test | 28 |
| Total | 168 |

Individual image source URLs, license metadata
and review decisions are recorded in the
reviewed candidate manifest.

## 4. Research Reproducibility

The project retains:

- Fixed training, validation and test splits
- Dataset duplicate and similarity audit records
- Source manifests
- SHA-256 checksums
- Saved model checkpoints
- Experimental metrics
- Confusion matrices
- Learning curves
- Forecast evaluation reports
- Software dependency versions

The HSV and MobileNetV3 comparison is exploratory:
the MobileNetV3 test results had already been inspected
before the same-split baseline comparison.

A new independent test dataset has not yet been evaluated.

## 5. Dataset Limitations

- Mango images originate from a limited geographic source.
- Negative images may differ in background and source.
- The negative test set contains only 28 images.
- Market reporting frequency varies by location.
- Historical observations may contain reporting gaps.
- External field validation is still required.
- Internal fruit quality and food safety cannot be
  established from these photographs alone.
- Image-specific and market dataset reuse conditions
  must be checked before further redistribution.

Weather and horticultural production data are not
claimed as verified inputs for the reported V2 models.


## 6. Local Archive Revisions

Mandi archive HEAD: 0960f76c6eac29442bcac5a8b27af82d8a9af4b4

Agricast archive HEAD: 08423251abbb3ca7b7674805c5ee63b83fa9941f
