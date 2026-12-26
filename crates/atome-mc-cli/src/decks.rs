// SPDX-License-Identifier: MIT

//! # Benchmark deck registry & Tier 1 ICSBEP builders
//!
//! Every deck references a geometry model, material map, nuclear data
//! bundle, tally requests, and its acceptance gate in
//! `doc/VALIDATION-THRESHOLDS.md`.
//!
//! ## Tiers (Paper 3 pre-registration)
//!
//! - Tier 1: ICSBEP fast-spectrum criticality (code-to-experiment
//!   anchor — never replaced; see `doc/VALIDATION-THRESHOLDS.md`). Typed
//!   [`DeckSpec`] metadata and runnable offline spherical builders
//!   ([`build_tier1_sphere_model`] and
//!   [`build_tier1_sphere_model_with_tables`]) are ready to plug in
//!   external `JEFF-3.3` HDF5 bundles.
//! - Tier 2: Superphénix 9-state campaign (7 hom + 2 het).
//! - Tier 3: 14.1 `MeV` D-T fusion breeding blankets.

use atome_mc_data::schema::{DOPPLER_MIN_K, ReactionChannel, TemperatureTable};
use atome_mc_data::xs::Material;
use atome_mc_kernel::geometry::{Geometry, Point};
use atome_mc_transport::eigenvalue::FissionModel;
use atome_mc_transport::history::{RunConfig, TransportContext};
use atome_mc_transport::source::SourceDist;
use atome_mc_transport::woodcock::RegionMap;

// - structures and enumerations section                                              - //

/// One benchmark deck summary entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deck {
    /// Deck identifier (CLI `--deck` value).
    pub id: &'static str,
    /// Validation tier (1 = ICSBEP, 2 = Superphénix, 3 = fusion).
    pub tier: u32,
    /// Short description.
    pub description: &'static str,
}

/// Geometry specification for a Tier 1 ICSBEP fast-critical assembly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tier1GeometrySpec {
    /// Bare homogeneous sphere centered at the origin.
    BareSphere {
        /// Core outer radius (cm).
        radius_cm: f64,
    },
    /// Concentric two-region reflected sphere centered at the origin.
    ReflectedSphere {
        /// Fissile core outer radius (cm).
        core_radius_cm: f64,
        /// Outer reflector radius (cm).
        outer_radius_cm: f64,
    },
    /// Equivalent homogeneous cylindrical fast critical assembly.
    CylinderAssembly {
        /// Equivalent core radius (cm).
        radius_cm: f64,
        /// Equivalent core half-height (cm).
        half_height_cm: f64,
    },
}

/// Typed specification for a Tier 1 ICSBEP fast-critical benchmark deck.
#[derive(Debug, Clone, PartialEq)]
pub struct DeckSpec {
    /// Deck identifier matching [`Deck::id`].
    pub id: &'static str,
    /// ICSBEP / `IRPhEP` evaluation identifier (e.g. `"PU-MET-FAST-001"`).
    pub icsbep_id: &'static str,
    /// Validation tier (`1` for ICSBEP fast criticality).
    pub tier: u32,
    /// Short human-readable benchmark description.
    pub description: &'static str,
    /// Benchmark geometry dimensions.
    pub geometry: Tier1GeometrySpec,
    /// Evaluated experimental benchmark `k_eff`.
    pub k_eff_exp: f64,
    /// 1-sigma experimental evaluation uncertainty on `k_eff_exp`.
    pub sigma_exp: f64,
    /// Code-to-code acceptance gate in pcm (`doc/VALIDATION-THRESHOLDS.md`).
    pub code_to_code_gate_pcm: f64,
    /// Nominal benchmark temperature (K) for Doppler-broadened CE bundles.
    pub temperature_k: f64,
    /// Nuclide set required when plugging in an external `JEFF-3.3` bundle.
    pub required_nuclides: &'static [&'static str],
    /// Prompt fission neutron yield `nu` for offline toy-xs baseline runs.
    pub toy_fission_nu: f64,
}

/// Runnable benchmark model assembled from a Tier 1 spherical [`DeckSpec`].
///
/// Carries authentic ICSBEP benchmark geometry (plus [`RegionMap`] for
/// two-region reflected spheres such as `icbep-flattop`) paired with either
/// external nuclear-data tables (`is_toy_xs == false`) or an explicit
/// `[toy-xs offline baseline]` fast-fissile data set (`is_toy_xs == true`).
#[derive(Debug, Clone)]
pub struct Tier1SphereModel {
    /// Source benchmark specification.
    pub spec: &'static DeckSpec,
    /// Transport context (geometry, materials, tables, source, run config).
    pub transport: TransportContext,
    /// Optional multi-region partition (`Some` for reflected spheres).
    pub regions: Option<RegionMap>,
    /// Fission model paired with the benchmark transport context.
    pub fission: FissionModel,
    /// `true` when constructed with fictitious offline toy cross sections.
    pub is_toy_xs: bool,
}

// - registry constants section                                                       - //

/// All registered decks (Tier 1/2/3 per `doc/VALIDATION-THRESHOLDS.md`).
pub const DECKS: &[Deck] = &[
    Deck {
        id: "icbep-jezebel",
        tier: 1,
        description: "Jezebel Pu-239 sphere",
    },
    Deck {
        id: "icbep-godiva",
        tier: 1,
        description: "Godiva U-235 sphere",
    },
    Deck {
        id: "icbep-flattop",
        tier: 1,
        description: "Flattop Pu/U reflected",
    },
    Deck {
        id: "icbep-zppr",
        tier: 1,
        description: "ZPPR fast critical assembly",
    },
    Deck {
        id: "spx-cmp",
        tier: 2,
        description: "SPX comparable hom nominal",
    },
    Deck {
        id: "spx-c1d",
        tier: 2,
        description: "SPX 1D hom model",
    },
    Deck {
        id: "spx-nominal",
        tier: 2,
        description: "SPX nominal hom state",
    },
    Deck {
        id: "spx-cmp-void",
        tier: 2,
        description: "SPX sodium-voided state",
    },
    Deck {
        id: "spx-cmp-ari",
        tier: 2,
        description: "SPX control-rod state (ARI)",
    },
    Deck {
        id: "spx-cmp-dop600",
        tier: 2,
        description: "SPX Doppler 600 K state",
    },
    Deck {
        id: "spx-cmp-dop2500",
        tier: 2,
        description: "SPX Doppler 2500 K state",
    },
    Deck {
        id: "spx-cmp-het",
        tier: 2,
        description: "SPX heterogeneous (ARO)",
    },
    Deck {
        id: "spx-cmp-het-ari",
        tier: 2,
        description: "SPX het rod state (ARI)",
    },
    Deck {
        id: "fusion-dt-lipb",
        tier: 3,
        description: "D-T LiPb breeding blanket",
    },
    Deck {
        id: "fusion-dt-ceramic",
        tier: 3,
        description: "D-T ceramic blanket",
    },
];

/// Typed Tier 1 ICSBEP fast-critical benchmark specifications.
///
/// Experimental `k_eff ± sigma_exp` and core/reflector dimensions follow the
/// ICSBEP / `IRPhEP` benchmark evaluations (`PU-MET-FAST-001`,
/// `HEU-MET-FAST-001`, `PU-MET-FAST-006`, `ZPPR-LMFR-EXP-002`).
pub const TIER1_SPECS: &[DeckSpec] = &[
    DeckSpec {
        id: "icbep-jezebel",
        icsbep_id: "PU-MET-FAST-001",
        tier: 1,
        description: "Jezebel bare delta-phase Pu-239 sphere",
        geometry: Tier1GeometrySpec::BareSphere { radius_cm: 6.3849 },
        k_eff_exp: 1.0000,
        sigma_exp: 0.0020,
        code_to_code_gate_pcm: 10.0,
        temperature_k: DOPPLER_MIN_K,
        required_nuclides: &["Pu-239", "Pu-240", "Pu-241", "Ga-69", "Ga-71"],
        toy_fission_nu: 3.17,
    },
    DeckSpec {
        id: "icbep-godiva",
        icsbep_id: "HEU-MET-FAST-001",
        tier: 1,
        description: "Godiva bare highly-enriched U-235 sphere",
        geometry: Tier1GeometrySpec::BareSphere { radius_cm: 8.7407 },
        k_eff_exp: 1.0000,
        sigma_exp: 0.0010,
        code_to_code_gate_pcm: 10.0,
        temperature_k: DOPPLER_MIN_K,
        required_nuclides: &["U-235", "U-238", "U-234"],
        toy_fission_nu: 2.60,
    },
    DeckSpec {
        id: "icbep-flattop",
        icsbep_id: "PU-MET-FAST-006",
        tier: 1,
        description: "Flattop-Pu Pu-239 core reflected by natural uranium",
        geometry: Tier1GeometrySpec::ReflectedSphere {
            core_radius_cm: 4.5332,
            outer_radius_cm: 24.142,
        },
        k_eff_exp: 1.0000,
        sigma_exp: 0.0030,
        code_to_code_gate_pcm: 10.0,
        temperature_k: DOPPLER_MIN_K,
        required_nuclides: &[
            "Pu-239", "Pu-240", "Pu-241", "Ga-69", "Ga-71", "U-238", "U-235",
        ],
        toy_fission_nu: 3.17,
    },
    DeckSpec {
        id: "icbep-zppr",
        icsbep_id: "ZPPR-LMFR-EXP-002",
        tier: 1,
        description: "ZPPR fast MOX/sodium critical assembly",
        geometry: Tier1GeometrySpec::CylinderAssembly {
            radius_cm: 90.0,
            half_height_cm: 45.78,
        },
        k_eff_exp: 1.0011,
        sigma_exp: 0.0012,
        code_to_code_gate_pcm: 10.0,
        temperature_k: DOPPLER_MIN_K,
        required_nuclides: &["Pu-239", "Pu-240", "U-238", "Na-23", "Fe-56", "O-16"],
        toy_fission_nu: 2.95,
    },
];

/// Fast-spectrum mono-energetic source energy (eV) used for offline toy-xs
/// Tier 1 sphere baseline runs.
const TOY_FAST_ENERGY_EV: f64 = 2.0e6;

// - lookup functions section                                                         - //

/// Returns the deck with the given identifier, if registered.
///
/// ```
/// use atome_mc_cli::decks;
///
/// let jezebel = decks::deck("icbep-jezebel");
/// assert_eq!(jezebel.map(|d| d.tier), Some(1));
/// assert_eq!(decks::deck("unknown"), None);
/// ```
#[must_use = "the deck lookup result should be checked"]
pub fn deck(id: &str) -> Option<&'static Deck> {
    DECKS.iter().find(|d| d.id == id)
}

/// Returns the typed Tier 1 [`DeckSpec`] for `id`, if it is a Tier 1 ICSBEP
/// benchmark deck.
///
/// ```
/// use atome_mc_cli::decks::{Tier1GeometrySpec, tier1_spec};
///
/// let spec = tier1_spec("icbep-jezebel");
/// assert_eq!(spec.map(|s| s.icsbep_id), Some("PU-MET-FAST-001"));
/// assert_eq!(
///     spec.map(|s| s.geometry),
///     Some(Tier1GeometrySpec::BareSphere { radius_cm: 6.3849 })
/// );
/// ```
#[must_use = "the Tier 1 deck specification should be checked"]
pub fn tier1_spec(id: &str) -> Option<&'static DeckSpec> {
    TIER1_SPECS.iter().find(|spec| spec.id == id)
}

/// Returns all typed Tier 1 ICSBEP benchmark specifications.
#[must_use = "the Tier 1 specifications are meant to be inspected"]
pub fn tier1_specs() -> &'static [DeckSpec] {
    TIER1_SPECS
}

/// Number of registered decks.
#[must_use = "the deck count is meant to be displayed or checked"]
pub fn deck_count() -> usize {
    DECKS.len()
}

/// All registered decks, in registration order.
#[must_use = "the deck list is meant to be displayed or checked"]
pub fn all() -> &'static [Deck] {
    DECKS
}

// - model builders section                                                           - //

/// Builds a fictitious constant one-group fast-fissile toy table for offline
/// smoke baselines (NOT nuclear data and NOT JEFF-3.3 qualification).
fn toy_fast_table(
    sigma_t: f64,
    sigma_s: f64,
    sigma_f: Option<f64>,
    sigma_c: f64,
) -> Result<TemperatureTable, String> {
    let mut reactions = vec![
        ReactionChannel {
            mt: 1,
            values: vec![sigma_t; 3],
            secondary: None,
        },
        ReactionChannel {
            mt: 2,
            values: vec![sigma_s; 3],
            secondary: None,
        },
        ReactionChannel {
            mt: 102,
            values: vec![sigma_c; 3],
            secondary: None,
        },
    ];
    if let Some(sf) = sigma_f {
        reactions.push(ReactionChannel {
            mt: 18,
            values: vec![sf; 3],
            secondary: None,
        });
    }
    TemperatureTable::new(
        DOPPLER_MIN_K,
        vec![1.0e5, TOY_FAST_ENERGY_EV, 2.0e7],
        reactions,
        vec![],
    )
    .map_err(|err| format!("toy fast table: {err}"))
}

/// Builds a runnable Tier 1 spherical benchmark model using caller-supplied
/// nuclear-data tables and materials (e.g., loaded from an external `JEFF-3.3`
/// HDF5 bundle), paired with the authentic ICSBEP sphere geometry.
///
/// For bare spheres (`icbep-jezebel`, `icbep-godiva`), expects `1` material.
/// For reflected spheres (`icbep-flattop`), expects `2` materials
/// (`[core, reflector]`) and populates `regions` via
/// [`RegionMap::concentric_spheres`].
///
/// ```
/// use atome_mc_cli::decks::build_tier1_sphere_model_with_tables;
/// use atome_mc_data::toy;
/// use atome_mc_transport::eigenvalue::FissionModel;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let table = toy::fissile_table()?;
/// let mat = toy::fissile_material();
/// let fission = FissionModel::new(3.17, toy::TOY_SOURCE_ENERGY)?;
/// let model = build_tier1_sphere_model_with_tables(
///     "icbep-jezebel",
///     vec![table],
///     vec![mat],
///     fission,
///     256,
///     42,
/// )?;
/// assert!(!model.is_toy_xs);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an error string when `deck_id` is unknown, does not have a
/// spherical geometry (`icbep-zppr`), `histories_per_batch` is zero, or the
/// material count does not match the benchmark's region count.
pub fn build_tier1_sphere_model_with_tables(
    deck_id: &str,
    tables: Vec<TemperatureTable>,
    materials: Vec<Material>,
    fission: FissionModel,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier1SphereModel, String> {
    if histories_per_batch == 0 {
        return Err("histories_per_batch must be positive".into());
    }
    let spec = tier1_spec(deck_id)
        .ok_or_else(|| format!("unknown Tier 1 ICSBEP deck: {deck_id}"))?;
    let (geometry, regions, expected_materials) = match spec.geometry {
        Tier1GeometrySpec::BareSphere { radius_cm } => {
            let geo =
                Geometry::sphere(radius_cm).map_err(|err| format!("geometry: {err}"))?;
            (geo, None, 1_usize)
        }
        Tier1GeometrySpec::ReflectedSphere {
            core_radius_cm,
            outer_radius_cm,
        } => {
            let (geo, reg) =
                RegionMap::concentric_spheres(&[core_radius_cm, outer_radius_cm])
                    .map_err(|err| format!("reflected geometry: {err}"))?;
            (geo, Some(reg), 2_usize)
        }
        Tier1GeometrySpec::CylinderAssembly { .. } => {
            return Err(format!(
                "{deck_id} ({}) uses cylindrical assembly geometry, \
                 not a Tier 1 sphere model",
                spec.icsbep_id
            ));
        }
    };
    if materials.len() != expected_materials {
        return Err(format!(
            "{deck_id} requires {expected_materials} material(s), got {}",
            materials.len()
        ));
    }
    let transport = TransportContext {
        geometry,
        materials,
        tables,
        source: SourceDist::Point {
            position: Point::new(0.0, 0.0, 0.0),
            energy: fission.secondary_energy(),
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 0,
            histories_per_batch,
            seed,
        },
    };
    Ok(Tier1SphereModel {
        spec,
        transport,
        regions,
        fission,
        is_toy_xs: false,
    })
}

/// Builds a runnable offline `[toy-xs offline baseline]` model for a Tier 1
/// spherical ICSBEP benchmark (`icbep-jezebel`, `icbep-godiva`, or
/// `icbep-flattop`).
///
/// The geometry uses the exact ICSBEP benchmark radii, while cross sections
/// are fictitious fast-metal toy constants (`is_toy_xs = true`) strictly for
/// offline smoke verification until external `JEFF-3.3` HDF5 bundles are
/// supplied via [`build_tier1_sphere_model_with_tables`].
///
/// ```
/// use atome_mc_cli::decks::build_tier1_sphere_model;
/// use atome_mc_kernel::geometry::Point;
///
/// # fn main() -> Result<(), String> {
/// let model = build_tier1_sphere_model("icbep-jezebel", 500, 42)?;
/// assert!(model.is_toy_xs);
/// assert_eq!(model.spec.icsbep_id, "PU-MET-FAST-001");
/// assert_eq!(
///     model.transport.geometry.locate(&Point::new(6.0, 0.0, 0.0)),
///     Some(0)
/// );
/// assert_eq!(
///     model.transport.geometry.locate(&Point::new(7.0, 0.0, 0.0)),
///     None
/// );
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an error string when `deck_id` is not a Tier 1 sphere deck or
/// `histories_per_batch` is zero.
pub fn build_tier1_sphere_model(
    deck_id: &str,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier1SphereModel, String> {
    let spec = tier1_spec(deck_id)
        .ok_or_else(|| format!("unknown Tier 1 ICSBEP deck: {deck_id}"))?;
    let (tables, materials) = match deck_id {
        "icbep-jezebel" => {
            // Fictitious Pu-239-scale fast-metal toy table (atom density ~0.037).
            let table = toy_fast_table(7.30, 5.20, Some(1.85), 0.25)?;
            let mat = Material {
                id: 0,
                nuclides: vec![(0, 0.037_05)],
            };
            (vec![table], vec![mat])
        }
        "icbep-godiva" => {
            // Fictitious HEU U-235-scale fast-metal toy table (atom density ~0.048).
            let table = toy_fast_table(6.80, 5.30, Some(1.25), 0.25)?;
            let mat = Material {
                id: 0,
                nuclides: vec![(0, 0.048_00)],
            };
            (vec![table], vec![mat])
        }
        "icbep-flattop" => {
            // Fictitious Pu-239 core + natural-U-scale fast reflector toy tables.
            let core_table = toy_fast_table(7.30, 5.20, Some(1.85), 0.25)?;
            let refl_table = toy_fast_table(7.10, 6.75, None, 0.35)?;
            let core_mat = Material {
                id: 0,
                nuclides: vec![(0, 0.037_05)],
            };
            let refl_mat = Material {
                id: 1,
                nuclides: vec![(1, 0.048_00)],
            };
            (vec![core_table, refl_table], vec![core_mat, refl_mat])
        }
        _ => {
            return Err(format!(
                "{deck_id} ({}) uses cylindrical assembly geometry, \
                 not a Tier 1 sphere model",
                spec.icsbep_id
            ));
        }
    };
    let fission = FissionModel::new(spec.toy_fission_nu, TOY_FAST_ENERGY_EV)
        .map_err(|err| format!("fission model: {err}"))?;
    let mut model = build_tier1_sphere_model_with_tables(
        deck_id,
        tables,
        materials,
        fission,
        histories_per_batch,
        seed,
    )?;
    model.is_toy_xs = true;
    Ok(model)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_tier1_decks_have_typed_specs() -> Result<(), String> {
        let tier1_decks: Vec<&Deck> = DECKS.iter().filter(|d| d.tier == 1).collect();
        assert_eq!(tier1_decks.len(), 4);
        assert_eq!(tier1_specs().len(), 4);
        for d in tier1_decks {
            let spec = tier1_spec(d.id)
                .ok_or_else(|| format!("missing Tier 1 spec for {}", d.id))?;
            assert_eq!(spec.tier, 1);
            assert!(spec.k_eff_exp > 0.9 && spec.k_eff_exp < 1.1);
            assert!(spec.sigma_exp > 0.0 && spec.sigma_exp < 0.01);
            assert_ne!(spec.required_nuclides.len(), 0);
        }
        Ok(())
    }

    #[test]
    fn jezebel_godiva_and_flattop_models_build_cleanly() -> Result<(), String> {
        let jezebel = build_tier1_sphere_model("icbep-jezebel", 500, 1)?;
        assert!(jezebel.is_toy_xs);
        assert!(jezebel.regions.is_none());
        assert_eq!(
            jezebel
                .transport
                .geometry
                .locate(&Point::new(6.38, 0.0, 0.0)),
            Some(0)
        );
        assert_eq!(
            jezebel
                .transport
                .geometry
                .locate(&Point::new(6.39, 0.0, 0.0)),
            None
        );

        let godiva = build_tier1_sphere_model("icbep-godiva", 500, 2)?;
        assert!(godiva.is_toy_xs);
        assert_eq!(
            godiva
                .transport
                .geometry
                .locate(&Point::new(8.74, 0.0, 0.0)),
            Some(0)
        );
        assert_eq!(
            godiva
                .transport
                .geometry
                .locate(&Point::new(8.75, 0.0, 0.0)),
            None
        );

        let flattop = build_tier1_sphere_model("icbep-flattop", 500, 3)?;
        assert!(flattop.is_toy_xs);
        let regions = flattop
            .regions
            .as_ref()
            .ok_or_else(|| "flattop must carry a 2-region map".to_string())?;
        assert_eq!(regions.len(), 2);
        assert_eq!(
            regions.locate(&flattop.transport.geometry, &Point::new(2.0, 0.0, 0.0)),
            Some(0)
        );
        assert_eq!(
            regions.locate(&flattop.transport.geometry, &Point::new(15.0, 0.0, 0.0)),
            Some(1)
        );
        assert_eq!(
            regions.locate(&flattop.transport.geometry, &Point::new(25.0, 0.0, 0.0)),
            None
        );

        // Non-spherical ZPPR and zero histories fail closed.
        assert!(build_tier1_sphere_model("icbep-zppr", 500, 1).is_err());
        assert!(build_tier1_sphere_model("icbep-jezebel", 0, 1).is_err());
        assert!(build_tier1_sphere_model("unknown", 500, 1).is_err());
        Ok(())
    }

    #[test]
    fn custom_table_builder_marks_non_toy_and_validates_materials() -> Result<(), String>
    {
        let table = toy_fast_table(7.0, 5.0, Some(1.8), 0.2)?;
        let mat = Material {
            id: 0,
            nuclides: vec![(0, 0.037)],
        };
        let fission =
            FissionModel::new(3.17, 2.0e6).map_err(|err| format!("fission: {err}"))?;
        let model = build_tier1_sphere_model_with_tables(
            "icbep-jezebel",
            vec![table.clone()],
            vec![mat.clone()],
            fission,
            256,
            99,
        )?;
        assert!(!model.is_toy_xs);
        // Material count mismatch for bare sphere fails closed.
        assert!(
            build_tier1_sphere_model_with_tables(
                "icbep-jezebel",
                vec![table],
                vec![mat.clone(), mat],
                fission,
                256,
                99,
            )
            .is_err()
        );
        Ok(())
    }
}
