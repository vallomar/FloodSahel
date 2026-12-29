# Data source inventory

Checked on 2026-12-29. "Downloaded" means the files were fetched and opened by this project.
"Page only" means only the documentation was read. Nothing else should be assumed to work.

| Dataset | Use | Format, resolution | Coverage | Licence | Login | Status |
|---|---|---|---|---|---|---|
| [Sen1Floods11 v1.1, hand-labelled](https://github.com/cloudtostreet/Sen1Floods11) | Model A training | GeoTIFF 512 x 512, 10 m, VV/VH in dB, EPSG:4326 | 11 flood events, 446 chips | Not stated in the repository: do not redistribute | No | **Downloaded**, all 446 pairs, MD5 checked |
| [GloFAS v4 discharge, via Open-Meteo](https://open-meteo.com/en/docs/flood-api) | Model B, river | JSON, daily, 0.05° | 2000-2024 used | Non-commercial API terms | No | **Downloaded**, 8 sites, no missing day |
| [ERA5 rain and soil moisture, via Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) | Model B | JSON, hourly, 0.25° | 2000-2024 used | Non-commercial API terms | No | **Downloaded**, 8 sites, no missing day |
| [Sentinel-1 GRD, Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD) | Mauritania pairs | GeoTIFF, 10 m | Since 2014 | Copernicus legal notice | **Yes** | Script written, not run: needs the author's account |
| [Copernicus GFM](https://global-flood.emergency.copernicus.eu/) | Reference flood masks, Mauritania | GeoTIFF, 20 m | 2015 to today | To confirm | To confirm | Page only |
| [UNOSAT FL20241022SEN](https://data.humdata.org/dataset/aac95fff-138b-4d73-9c77-c37c478d65b2) | Reference, October 2024 | VIIRS water depth, 30 m | Senegalese bank (Saint-Louis, Matam) | To confirm | To confirm | Page only |
| [Global Flood Database](https://developers.google.com/earth-engine/datasets/catalog/GLOBAL_FLOOD_DB_MODIS_EVENTS_V1) | Event history | MODIS, 250 m | 913 events, 2000-02 to 2018-12 | CC BY-NC 4.0 | Yes (Earth Engine) | Page only |
| [GloFAS on EWDS](https://ewds.climate.copernicus.eu/datasets/cems-glofas-historical) | Official source of the discharge | GRIB2/NetCDF, 0.05° | Since 1979 | CEMS-FLOODS licence | Yes | Page only |

## Facts found while inspecting the files

1. **Sen1Floods11 comes from Earth Engine `S1_GRD`** (dB, no radiometric terrain correction). Mauritanian
   scenes must come from the same product. RTC products would shift the model input.
2. **The official train/valid/test lists mix chips of the same events**, so this project splits by event.
3. **A town is not on the modelled river.** At the approximate coordinates of Gouraye, GloFAS gives
   0.03 m³/s in October 2024. The ingestion script therefore searches for the river cell nearby.
4. **Near Boghé the modelled river runs about 67 km too far south.** The cell is set by hand.
5. **The discharge is not one homogeneous series.** Open-Meteo states that its reanalysis ends in July 2022.
   Later values come from another GloFAS run, and all of 2022-2024 is in the test period.

## Do the two documented floods have what we need?

| | Senegal River, October 2024 | Rainfall, 25 July to 3 August 2022 |
|---|---|---|
| Documented by | Le Calame, IFRC/ECHO, OMVS | IFRC, ReliefWeb, GDACS 1101594 |
| Signal in our forecasting data | **Yes.** About 5,900 m³/s at Gouraye on 14 October, the day the villages were reported flooded. 2024 has the highest yearly peak there since 2000 | **Weak.** ERA5 gives 16.7 mm at Kiffa on 30 July: a 0.25° grid smooths local storms |
| Sentinel-1 imagery | In the mission period; exact scenes not checked yet | In the mission period; exact scenes not checked yet |
| Reference mask | GFM to extract; UNOSAT covers the Senegalese bank | GFM to extract; no map listed on ReliefWeb |

The July 2023 flood in Boghé (GLIDE FL-2023-000146-MRT) shows the same weakness: ERA5 has 11 mm at Boghé
on 31 July but 69 mm at Kaédi. IMERG or CHIRPS should be tested as rainfall sources.
