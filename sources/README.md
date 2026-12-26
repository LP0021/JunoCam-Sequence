# Source index

| Source | Use |
|---|---|
| [Mission Juno · Perijove 36](https://www.missionjuno.swri.edu/junocam/processing?phases%5B%5D=PERIJOVE+36) | Browse the close pass and download original image products. |
| [NASA PDS · JunoCam](https://pds-atmospheres.nmsu.edu/data_and_services/atmospheres_data/JUNO/junocam.html) | Archive documentation, instrument details and data access. |
| [NASA · Juno orbits](https://science.nasa.gov/mission/juno/juno-orbits/) | Encounter numbering and dates. |
| [Hansen et al. · Junocam: Juno’s Outreach Camera](https://doi.org/10.1007/s11214-014-0079-x) | Camera design, image strips and reconstruction. |

## Following an observation

Find a product in [pj36.csv](../results/pj36.csv) by identifier or UTC. The first is JNCE_2021245_36C00019_V01 at 21:50:56 UTC on 2 September 2021. The frame column is zero-based within PJ36. The synthetic_after column counts generated frames up to the next observation. The final row has zero.

The report combines selected fields from the R3 chronology and Stable HD logs. The recorded hash flag indicates whether each local input matched its reference at run time. The status field flags cases where translation can affect orientation. The [held-out comparison](../results/heldout.json) names the two input products A and C and the intermediate observation omitted from synthesis.

## Local rendering boundary

The public source comes from V5.8 Final R3 StableHD with personal directory defaults replaced. Version numbers in imported filenames identify dependencies used together in R3. No previous release packages are included.

The renderer expects the private study catalogue, location bins, map-projected images, source_hashes.csv, PJ36_reference.csv, reference_masks/, fonts/ and C2_FULL_REFERENCE.zip. The separate mosaic path also uses E_EXPANDED_REFERENCE.zip. These files and the original environment are outside this repository. A gallery download alone cannot recreate them. Run the metadata check described in the [README](../README.md) on a fresh checkout.

## Attribution

Credit JunoCam imagery to NASA/JPL-Caltech/SwRI/MSSS and identify any additional processing separately. Consult the individual source record for credit and reuse terms. This repository does not distribute mission images or grant rights to third-party material.
