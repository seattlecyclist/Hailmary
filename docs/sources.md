# Data sources, checked December 30, 2026

Everything here is free. "Live" means a request from the build machine succeeded. "Page" means the official page was read through a web reader, which sometimes returned a copy a few days old, because the build machine's network blocks that site.

| Source | Access and coverage | Terms |
| --- | --- | --- |
| [MRMS radar grids](https://registry.opendata.aws/noaa-mrms-pds/) (`noaa-mrms-pds`) | Live, no account. MESH files exist for October 14, 2020 and December 30, 2026, and none for October 13, 2020 | "NOAA data disseminated through NODD are open to the public and can be used as desired." NOAA asks for attribution for unaltered data |
| `ProbSevere/` in the same bucket | Live. First folder is October 14, 2020, and files exist for December 30, 2026 | Same bucket and terms. Leave the lightning fields out until NOAA confirms them |
| `Model_0degC_Height_00.50` in the same bucket | Live. Hourly files, checked for June 1, 2025 | Same bucket and terms |
| [HRRR weather model](https://registry.opendata.aws/noaa-hrrr-pds) (`noaa-hrrr-bdp-pds`) | Live, no account. `wrfsfcf00` and its `.idx` exist for October 14, 2020 and December 30, 2026 | Same NODD wording as MRMS |
| [Storm Events](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/) | Page. Files listed for 2020 to 2026, last revised November 19, 2026. Blocked for direct download here | [data.gov lists it](https://catalog.data.gov/dataset/ncdc-storm-events-database) as CC0 public domain. See the mPING question below |
| [Iowa Environmental Mesonet storm reports](https://mesonet.agron.iastate.edu/request/gis/lsrs.phtml) | Page. Menus run from 2003 to 2026. Blocked for direct download here | [Public domain](https://mesonet.agron.iastate.edu/disclaimer.php), "may be used freely by anyone for any lawful purpose". Attribution appreciated |

## Open: hail reports that came through mPING

Some storm reports were first sent through the mPING phone app. [mPING's own license](https://mping.ou.edu/static/mping/license_text.html) is non-commercial, needs written permission for redistribution, and says submitted reports belong to the University of Oklahoma. Storm Events is listed as public domain. Nothing found says which one governs an mPING report once the National Weather Service has republished it. Until that is answered, this repository holds no hail records.

## ProbHail

The [ProbSevere version 3 page](https://cimss.ssec.wisc.edu/probsevere/ps) confirms severe hail means 1 inch or larger and that version 3 became operational at NOAA in August 2025. It does not state the lead time, so "within the next hour" is still unconfirmed.

## How soon radar files appear

Files reach the bucket after their time stamp. Over about 718 files per field on December 30, 2026, the longest delay was 77 s for MESH, 73 s for VIL and 110 s for the height of 60 dBZ above -20C. The "during the storm" mode therefore counts a file as available 120 s after its stamp.
