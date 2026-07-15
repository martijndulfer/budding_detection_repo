# Interpretable Mother-Candidate Feature Specification

> This Markdown file is bundled with `mother_assignment.features.interpretable_v2` and mirrors the verified PDF feature specification.
> The formulas and feature names correspond to the v2 implementation in `interpretable_v2.py`.

             Interpretable Mother-Candidate Feature Specification
   Biologically motivated and mathematically explicit feature definitions for budding-yeast
                                   mother assignment

     Generated from the current implementation of interpretable_feature_experiment.py

                                                     2026-05-18


Contents
1. Purpose and scope                                                                                                  4

2. Inputs, objects, and notation                                                                                      4
   2.1 Input data . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .     4
   2.2 Full-frame mask reconstruction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .       4
   2.3 Event-candidate notation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .       4
   2.4 Core helper definitions . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .    5
         Mask centroid . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .    5
         Candidate boundary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .       5
         Candidate boundary band . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .        5
         Distance to candidate boundary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .       5
         Clipping and normalization . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .       5

3. Candidate generation                                                                                               6
   3.1 Early bud union . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .      6
   3.2 Candidate-generation score . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .       6
   3.3 Candidate output . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .     7

4. Contact and geometry features                                                                                      7
   4.1 Bud-candidate overlap . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .      7
        early_bud_overlap_mean . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .          7
        early_bud_overlap_max . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .           7
        early_bud_overlap_positive_fraction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .               7
        lifetime_bud_overlap_mean . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .           7
        lifetime_bud_overlap_max . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .            8
        lifetime_bud_overlap_positive_fraction . . . . . . . . . . . . . . . . . . . . . . . . . . . .                8
   4.2 Boundary-band overlap . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .        8
        birth_band_overlap . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .          8
        early_band_overlap_mean . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .           8
   4.3 Boundary-distance features . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .       8
        birth_boundary_distance_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .            8
        early_boundary_distance_mean_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .               9
        early_boundary_distance_min_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .              9
        boundary_distance_slope_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .            9
        early_close_then_separating . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .             9
   4.4 Centroid proximity . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .     9
        centroid_proximity_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .           9
   4.5 Composite contact score . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .     10
        contact_support . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .        10

5. Motion features                                                                                                   10
   5.1 Motion vectors . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .    10
   5.2 Local bud-facing boundary normal . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .        10
   5.3 motion_validity . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .       11




   5.4 relative_outward_motion_support . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .           11
   5.5 relative_inward_motion_contradiction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .              11
   5.6 relative_tangential_motion_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .           11
   5.7 Motion magnitude features . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .       12
        bud_motion_magnitude_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .          12
        candidate_motion_magnitude_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .            12
        relative_motion_magnitude_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .             12
   5.8 Boundary-normal components . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .        12
        motion_boundary_normal_y and motion_boundary_normal_x . . . . . . . . . . . . . . . . . .                    12

6. Mother plausibility features                                                                                      12
   6.1 Track age . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .   12
        mother_age_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .        12
        candidate_too_young_penalty . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .            13
   6.2 Candidate area . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .    13
        candidate_area_birth_norm . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .          13
        candidate_area_plausibility . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .            13

7. Image-neck and corridor features                                                                                  13
   7.1 Birth line-of-sight occlusion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .   13
        line_of_sight_blocked_fraction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .             13
        line_of_sight_clear_fraction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .           14
   7.2 Corridor crossing geometry . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .      14
   7.3 Corridor cost . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .   14
   7.4 Reference membrane costs . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .      14
   7.5 Corridor ease . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .   15
   7.6 Temporal window . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .       15
   7.7 Aggregated neck features . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .      15
        neck_corridor_ease_mean . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .          15
        neck_corridor_ease_max . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .         15
        neck_corridor_persistent_fraction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .              15
        neck_corridor_occluded_fraction_mean . . . . . . . . . . . . . . . . . . . . . . . . . . . . .               15
        neck_corridor_valid_frame_fraction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .             16
        early_neck_corridor_ease_mean . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .            16
        post_birth_neck_corridor_ease_mean . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .             16
        neck_corridor_cost_mean . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .          16
        neck_reference_cost_mean . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .           16
        neck_reference_n_valid_mean . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .            16

8. Complete feature list by family                                                                                   16
   8.1 Contact / geometry . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .      16
   8.2 Motion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .    17
   8.3 Mother plausibility . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .   17
   8.4 Image neck / corridor . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .     17
   8.5 Candidate deformation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .     18
   8.6 Stable feature subset used by stable_v3 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .     18

9. Missing-value and validity behavior                                                                               17

10. Experimental interpretation                                                                                      18

11. Candidate-set implications                                                                                       18

12. Recommended model interpretation                                                                                 18






Contents





1. Purpose and scope
This document specifies the feature set implemented in interpretable_feature_experiment.py for mother-
cell assignment in budding yeast microscopy. The aim of the implementation is to produce a fixed, biologically
interpretable event-candidate feature vector for every budding event and every plausible candidate mother cell.
The biological question is:
     Given a detected bud event and a shortlist of possible mother cells, which candidate is the true
     mother from which the bud emerged?
The implementation translates this into five evidence families:
  1. Contact and geometry: Does the bud physically touch or arise near this candidate’s boundary/cortex?
  2. Motion: Does the bud move outward through this candidate’s local bud-facing boundary, after subtract-
     ing candidate movement?
  3. Mother plausibility: Is the candidate mature and morphologically plausible as a mother cell?
  4. Image-neck / corridor evidence: Is there an edge-image-derived low-cost corridor through the
     candidate-facing membrane toward the bud, after correcting for occlusion by other cells?
  5. Candidate deformation: Does the candidate boundary show bud-facing local protrusion/shape change
     and time-coupled deformation around bud birth?
The current implementation exports 59 features:
  • 15 contact/geometry features;
  • 9 motion features;
  • 4 mother-plausibility features;
  • 12 image-neck / corridor features;
  • 19 candidate-deformation features.
The document is based on the actual current code, including the current defaults, clipping behavior, missing-
data behavior, and feature names.


2. Inputs, objects, and notation
2.1 Input data
For each movie, the script loads:
  • bud_regions.csv: table of bud detections, with event_id, frame, bounding box, and detection ID.
  • budding_regions_detection_masks.npz: cropped binary masks for bud detections.
  • cell_regions.csv: table of cell detections, with cell_id, frame, bounding box, and detection ID.
  • cell_detection_masks.npz: cropped binary masks for cell detections.
  • bud_mother_rois_propagated_long.csv (or anchored_mother_roi_long.csv): propagated ROI-based mother annotations.
  • image_movie_tif: edge-enhanced brightfield movie used for image-neck / corridor features.
Detection IDs may be stored either as integers or strings such as d123. The implementation parses d123 to
integer 123, and later searches NPZ keys in the order d123, 123, and integer 123.

2.2 Full-frame mask reconstruction
Each NPZ mask is stored as a cropped binary mask and is pasted into the full movie frame using the bounding
box from the region CSV. For a crop with bounding box (𝑦0 , 𝑦1 , 𝑥0 , 𝑥1 ), the reconstructed mask is

                                          𝑀 crop (𝑦 − 𝑦0 , 𝑥 − 𝑥0 ),   𝑦0 ≤ 𝑦 < 𝑦 1 , 𝑥 0 ≤ 𝑥 < 𝑥 1 ,
                      𝑀 full (𝑦, 𝑥) = {
                                          0,                           otherwise.

The code clips both the crop and target slice to guard against minor historical inconsistencies between crop
shape and bounding-box size.

2.3 Event-candidate notation
For budding event 𝑒 and candidate cell 𝑐:
  • 𝑡𝑏 : bud birth frame, defined as the first frame in which the bud event has a mask.
  • 𝑡𝑒 : last frame in which the bud event has a mask.
  • 𝑇𝑒 : set of frames where the bud mask exists.
  • 𝑇𝑒early : first early_window_frames frames of 𝑇𝑒 ; default is 4.



  • 𝐵𝑡 : bud mask for event 𝑒 at frame 𝑡.
  • 𝐶𝑐,𝑡 : candidate-cell mask for cell 𝑐 at frame 𝑡.
  • 𝜇(𝑀 ): centroid of mask 𝑀 .
  • 𝜕𝐶𝑐,𝑡 : candidate-cell boundary pixels.
  • |𝑀 |: area of a binary mask, in pixels.
All features are computed for a single event-candidate pair (𝑒, 𝑐).

2.4 Core helper definitions
Mask centroid
For a non-empty binary mask 𝑀 ,

                                               1            1
                                    𝜇(𝑀 ) = ⎛
                                            ⎜        ∑ 𝑦,         ∑ 𝑥⎞  ⎟.
                                              |𝑀 | (𝑦,𝑥)∈𝑀 |𝑀 | (𝑦,𝑥)∈𝑀
                                            ⎝                           ⎠

If the mask is empty, the centroid is treated as missing.

Candidate boundary
The implementation approximates a one-pixel boundary by subtracting a one-pixel erosion:


                                             𝜕𝐶 = 𝐶 ∖ erode(𝐶, 1).

In code:
eroded = ndi.binary_erosion(mask, iterations=1)
boundary = mask & ~eroded

Candidate boundary band
The candidate boundary band approximates the cell cortex:


                                 Band(𝐶) = dilate(𝐶, 𝑟outer ) ∖ erode(𝐶, 𝑟inner ).

Defaults:
  • 𝑟inner = 1 iteration;
  • 𝑟outer = 3 iterations.
Biological meaning: this band represents the local cortical region where budding is expected to occur.

Distance to candidate boundary
For a point 𝑝, usually a bud centroid,


                                             𝑑𝜕𝐶 (𝑝) = min ‖𝑝 − 𝑞‖2 .
                                                        𝑞∈𝜕𝐶


Clipping and normalization
The implementation uses


                                         clip01 (𝑥) = min(1, max(0, 𝑥)).

The default distance reference is


                                                  𝑑ref = 12 px.

Distance-to-closeness transformations use




                                                                               𝑑
                                        closeness(𝑑) = clip01 (1 −                 ).
                                                                              𝑑ref

Thus a distance of 0 gives 1, while a distance of at least 12 pixels gives 0.


3. Candidate generation
Candidate generation is not the final ranking model. It is a permissive shortlist step designed to keep plausible
mother cells, after which the interpretable features and classifier perform the ranking.

3.1 Early bud union
The script takes the first mother_birth_frames frames after birth, default from the config, and forms an early
bud union

                                                    𝑈𝐵 =     ⋃         𝐵𝑡 .
                                                           𝑡∈𝑇𝑒birth


It also computes the mean early bud centroid

                                                𝑝𝐵
                                                 ̄ =       ∑ 𝜇(𝐵𝑡 ),
                                                       𝑁 𝑡∈𝑇 birth
                                                              𝑒



using only frames with a valid bud centroid.
A candidate search band around the early bud union is


                                        Bandbud = dilate(𝑈𝐵 , 𝑟cand ) ∖ 𝑈𝐵 .

The dilation radius is mother_candidate_band_dilation_iters from the config.

3.2 Candidate-generation score
For each cell visible near birth, the candidate generator computes

                                                1                    1
              𝑆cand (𝑐) = 2.0 𝑂band (𝑐) +              + 0.25                   + 0.10 𝐴age (𝑐) + 𝑏fallback .
                                            1 + 𝑑𝜕 (𝑐)        1 + 𝑑centroid (𝑐)

where

                                                           |𝐶𝑐 ∩ Bandbud |
                                             𝑂band (𝑐) =                   ,
                                                             | Bandbud |

                                                   𝑑𝜕 (𝑐) = 𝑑𝜕𝐶𝑐 (𝑝𝐵
                                                                   ̄ ),


                                             𝑑centroid (𝑐) = ‖𝜇(𝐶𝑐 ) − 𝑝𝐵
                                                                        ̄ ‖2 ,

and

                                                                age(𝑐)
                                     𝐴age (𝑐) = clip01 (                   ).
                                                            min_age_frames

The primary pass applies the minimum-age filter. If too few candidates are found, a fallback pass searches
nearby frames without the age filter and adds a small fallback penalty.





3.3 Candidate output
Candidates are sorted by decreasing candidate score, then increasing distance, then cell ID. The top
max_candidates are kept. In the recent experiments, max_candidates = 8, but top-K analysis showed that
the manually annotated mother was always present by the top 4 candidates in the current annotated dataset.


4. Contact and geometry features
This family tests the main biological hypothesis that the true mother is physically attached to the bud, especially
at birth and during early bud emergence.

4.1 Bud-candidate overlap
For each frame 𝑡 ∈ 𝑇𝑒 ,

                                                          |𝐵𝑡 ∩ 𝐶𝑐,𝑡 |
                                               𝑜𝑡 (𝑐) =                .
                                                             |𝐵𝑡 |

The denominator is bud area. This asks: what fraction of the bud mask is explained by or touching the
candidate?

early_bud_overlap_mean
                               early_bud_overlap_mean(𝑐) =                      ∑ 𝑜𝑡 (𝑐).
                                                                   |𝑇𝑒early | 𝑡∈𝑇 early
                                                                                   𝑒



Direction: higher is better.
Biological interpretation: sustained early physical contact between bud and candidate.

early_bud_overlap_max
                                  early_bud_overlap_max(𝑐) = max 𝑜𝑡 (𝑐).
                                                                       𝑡∈𝑇𝑒early


Direction: higher is better.
Biological interpretation: captures at least one strong early contact frame, which is useful when segmentation
is intermittent.

early_bud_overlap_positive_fraction
                    early_bud_overlap_positive_fraction(𝑐) =                           ∑ 1[𝑜𝑡 (𝑐) > 0].
                                                                       |𝑇𝑒early | 𝑡∈𝑇 early
                                                                                           𝑒



Direction: higher is better.
Biological interpretation: how often any early contact exists. This feature is coarse and tie-prone; it is often
better as a contact-validity cue than as a precise ranking feature.

lifetime_bud_overlap_mean
                                lifetime_bud_overlap_mean(𝑐) =                   ∑ 𝑜 (𝑐).
                                                                           |𝑇𝑒 | 𝑡∈𝑇 𝑡
                                                                                       𝑒



Direction: higher is better.
Biological interpretation: average physical association over the entire detected bud lifetime.





lifetime_bud_overlap_max
                                   lifetime_bud_overlap_max(𝑐) = max 𝑜𝑡 (𝑐).
                                                                          𝑡∈𝑇𝑒


Direction: higher is better.
Biological interpretation: strongest observed bud-candidate contact over the event.

lifetime_bud_overlap_positive_fraction
                      lifetime_bud_overlap_positive_fraction(𝑐) =                  ∑ 1[𝑜𝑡 (𝑐) > 0].
                                                                             |𝑇𝑒 | 𝑡∈𝑇
                                                                                     𝑒



Direction: higher is better.
Biological interpretation: persistence of any contact across the bud lifetime.

4.2 Boundary-band overlap
For each frame,

                                                      |𝐵𝑡 ∩ Band(𝐶𝑐,𝑡 )|
                                           𝑏𝑡 (𝑐) =                      .
                                                             |𝐵𝑡 |

This asks whether the bud is located at the candidate cortex rather than merely near the candidate centroid.

birth_band_overlap
                                        birth_band_overlap(𝑐) = 𝑏𝑡𝑏 (𝑐).

Direction: higher is better.
Biological interpretation: the bud lies in the candidate’s cortical band at birth.

early_band_overlap_mean
                               early_band_overlap_mean(𝑐) =                     ∑ 𝑏𝑡 (𝑐).
                                                                   |𝑇𝑒early | 𝑡∈𝑇 early
                                                                                 𝑒



Direction: higher is better.
Biological interpretation: sustained early association with the candidate cortex.

4.3 Boundary-distance features
For each frame,

                                          𝑑𝑡 (𝑐) = min ‖𝜇(𝐵𝑡 ) − 𝑞‖2 .
                                                      𝑞∈𝜕𝐶𝑐,𝑡


The normalized closeness is

                                                                  𝑑𝑡 (𝑐)
                                          𝐷𝑡 (𝑐) = clip01 (1 −           ).
                                                                   𝑑ref

birth_boundary_distance_norm
                                  birth_boundary_distance_norm(𝑐) = 𝐷𝑡𝑏 (𝑐).

Direction: higher is better.
Biological interpretation: the bud is born close to this candidate’s boundary. This was one of the strongest
single-feature predictors.




early_boundary_distance_mean_norm
Let

                                            ̄
                                          𝑑early (𝑐) = mean𝑡∈𝑇𝑒early 𝑑𝑡 (𝑐).

Then

                                                                                      ̄
                                                                                    𝑑early (𝑐)
                     early_boundary_distance_mean_norm(𝑐) = clip01 (1 −                        ).
                                                                                        𝑑ref

Direction: higher is better.
Biological interpretation: average early closeness to the candidate boundary.

early_boundary_distance_min_norm
                                                                               min𝑡∈𝑇𝑒early 𝑑𝑡 (𝑐)
                  early_boundary_distance_min_norm(𝑐) = clip01 (1 −                                  ).
                                                                                      𝑑ref

Direction: higher is better.
Biological interpretation: closest early approach between bud centroid and candidate boundary. This feature
is robust to one or two bad segmentation frames and was among the best single-feature predictors.

boundary_distance_slope_norm
The implementation fits a linear slope to the sequence of boundary distances over bud-available frames. If
frame indices are 𝑖 = 0, … , 𝑛 − 1 and valid distances are 𝑑𝑖 , then

                                                              ̄ 𝑖 − 𝑑)̄
                                                     ∑𝑖 (𝑖 − 𝑖)(𝑑
                                            𝑠(𝑐) =                      .
                                                        ∑ (𝑖 − 𝑖)̄ 2
                                                           𝑖

The feature is

                                                                                𝑠(𝑐)
                               boundary_distance_slope_norm(𝑐) = clip01 (            ).
                                                                                𝑑ref

Direction: higher can be supportive, but only in context.
Biological interpretation: a bud may start near the mother boundary and then move outward, increasing the
boundary distance over time.

early_close_then_separating
early_close_then_separating(𝑐) = early_boundary_distance_min_norm(𝑐)⋅boundary_distance_slope_norm(𝑐).

Direction: higher is better.
Biological interpretation: combines the developmental pattern of starting close to the candidate boundary and
then separating outward.

4.4 Centroid proximity
centroid_proximity_norm
At birth,


                                          𝑟(𝑐) = ‖𝜇(𝐵𝑡𝑏 ) − 𝜇(𝐶𝑐,𝑡𝑏 )‖2 .

The feature is




                                                                                  𝑟(𝑐)
                               centroid_proximity_norm(𝑐) = clip01 (1 −                 ).
                                                                                  4𝑑ref

Direction: higher is better.
Biological interpretation: the candidate is spatially near the bud. This is less specific than boundary distance
because large neighboring cells can have nearby centroids without being the mother.

4.5 Composite contact score
contact_support
   contact_support(𝑐) = clip01 (0.35 max 𝑜𝑡 (𝑐) + 0.25 mean𝑡∈𝑇𝑒early 𝑜𝑡 (𝑐)
                                      𝑡∈𝑇𝑒early

                                  + 0.20 mean𝑡∈𝑇𝑒early 𝑏𝑡 (𝑐) + 0.20 early_boundary_distance_min_norm(𝑐)).

Direction: higher is better.
Biological interpretation: a hand-designed composite summarizing early physical contact, boundary-band asso-
ciation, and boundary closeness. This was one of the strongest single-feature predictors.


5. Motion features
Motion features ask whether the bud moves outward through the candidate’s local bud-facing boundary. The
current implementation uses relative motion and a local boundary normal rather than raw centroid displacement
alone.

5.1 Motion vectors
The motion window is


                                     𝑇𝑒motion = {𝑡𝑏 , 𝑡𝑏 + 1, … , 𝑡𝑏 + 𝐹motion },

where motion_future_frames = 3 by default.
The bud and candidate motion vectors are defined using the first and last valid centroids in the motion window:


                                             𝑣𝐵 = 𝜇(𝐵last ) − 𝜇(𝐵first ),


                                             𝑣𝐶 = 𝜇(𝐶last ) − 𝜇(𝐶first ).

The relative bud motion is


                                                     𝑣rel = 𝑣𝐵 − 𝑣𝐶 .

Subtracting candidate motion partially corrects for drift, global translation, and candidate-cell movement.

5.2 Local bud-facing boundary normal
At birth, the code finds the candidate boundary point closest to the bud centroid:


                                        𝑞 ∗ (𝑐) = arg min ‖𝑞 − 𝜇(𝐵𝑡𝑏 )‖2 .
                                                       𝑞∈𝜕𝐶𝑐,𝑡𝑏


The local outward normal is approximated by

                                                       𝑞 ∗ (𝑐) − 𝜇(𝐶𝑐,𝑡𝑏 )
                                              𝑛𝑐 =                            .
                                                     ‖𝑞 ∗ (𝑐) − 𝜇(𝐶𝑐,𝑡𝑏 )‖2

If this is degenerate, the fallback normal points from the boundary point toward the bud.


5.3 motion_validity
Motion is valid if all of the following are true:
  1. at least two bud centroids are available;
  2. at least two candidate centroids are available;
  3. bud displacement is at least motion_min_bud_displacement_px, default 1 px;
  4. candidate area coeﬀicient of variation is no more than motion_max_candidate_area_cv, default 0.35;
  5. a non-zero local boundary normal exists.
Thus


                                           motion_validity(𝑐) ∈ {0, 1}.

Biological interpretation: prevents segmentation jitter from becoming fake evidence of bud growth.

5.4 relative_outward_motion_support
Let

                                                              𝑣rel ⋅ 𝑛𝑐
                                                    𝜌(𝑐) =                .
                                                             ‖𝑣rel ‖‖𝑛𝑐 ‖

Then


                 relative_outward_motion_support(𝑐) = motion_validity(𝑐) clip01 (max(𝜌(𝑐), 0)).

Direction: higher is better.
Biological interpretation: the bud moves outward along the candidate’s local bud-facing normal. This is weak
positive support because bud motion can be noisy or tangential.

5.5 relative_inward_motion_contradiction
            relative_inward_motion_contradiction(𝑐) = motion_validity(𝑐) clip01 (max(−𝜌(𝑐), 0)).

Direction: lower is better.
Biological interpretation: the bud appears to move inward toward the candidate, contradicting outward emer-
gence from that candidate.

5.6 relative_tangential_motion_norm
The normal component is

                                                      𝑣∥ = 𝑣rel ⋅ 𝑛𝑐 ,

and the tangential magnitude is


                                           ‖𝑣⟂ ‖ = √max(0, ‖𝑣rel ‖2 − 𝑣∥2 ).

The feature is

                                                                                      ‖𝑣⟂ ‖
                   relative_tangential_motion_norm(𝑐) = motion_validity(𝑐) clip01 (         ).
                                                                                      𝑑ref

Direction: contextual.
Biological interpretation: bud movement along, rather than out of, the candidate boundary. This is not
necessarily wrong, because apparent motion can be tangential in crowded or deforming cells.





5.7 Motion magnitude features
bud_motion_magnitude_norm
                                                                                ‖𝑣𝐵 ‖
                              bud_motion_magnitude_norm(𝑐) = clip01 (                 ).
                                                                                 𝑑ref

Context feature: amount of measurable bud movement.

candidate_motion_magnitude_norm
                                                                                   ‖𝑣𝐶 ‖
                           candidate_motion_magnitude_norm(𝑐) = clip01 (                 ).
                                                                                    𝑑ref

Context feature: amount of candidate movement or segmentation jitter.

relative_motion_magnitude_norm
                                                                                  ‖𝑣rel ‖
                            relative_motion_magnitude_norm(𝑐) = clip01 (                  ).
                                                                                   𝑑ref

Context feature: magnitude of bud movement after candidate movement is subtracted.

5.8 Boundary-normal components
motion_boundary_normal_y and motion_boundary_normal_x
These are simply the two components of 𝑛𝑐 :


                 motion_boundary_normal_y = 𝑛𝑐,𝑦 ,             motion_boundary_normal_x = 𝑛𝑐,𝑥 .

They are context/orientation features. They are not inherently higher-is-better or lower-is-better. They could
capture orientation biases and should be interpreted cautiously.


6. Mother plausibility features
These features encode the biological prior that a true mother should be mature and cell-like.

6.1 Track age
Candidate track age at bud birth is


                                              age(𝑐, 𝑒) = 𝑡𝑏 − 𝑡first (𝑐),

where 𝑡first (𝑐) is the first frame in which the cell track appears.
This is a track age, not necessarily the true biological age. Track fragmentation can make old cells appear
young.

mother_age_norm
                                                                        age(𝑐, 𝑒)
                                   mother_age_norm(𝑐) = clip01 (                  ),
                                                                          𝑎ref

where mature_age_reference_frames = 20 by default.
Direction: higher is generally better.





candidate_too_young_penalty
                                                                            age(𝑐, 𝑒)
                           candidate_too_young_penalty(𝑐) = clip01 (1 −               ).
                                                                              𝑎ref

Direction: lower is better.
Biological interpretation: very young tracks are less likely mothers, but this should remain a soft feature. Hard
age filtering removed true mothers in post-hoc experiments.

6.2 Candidate area
At birth,


                                                  𝐴𝑐 = |𝐶𝑐,𝑡𝑏 |.

candidate_area_birth_norm
                                                                           𝐴𝑐
                               candidate_area_birth_norm(𝑐) = clip01 (          ),
                                                                           𝐴ref

where area_reference_px = 700.
Direction: generally higher is more mature, but the relationship is not strictly monotonic because extremely
large masks can be implausible.

candidate_area_plausibility
With defaults


                                   𝐴min = 150,    𝐴max = 3000,     𝐴ref = 700,

the area plausibility is

                                             ⎧1,                       𝐴min ≤ 𝐴𝑐 ≤ 𝐴max ,
                                             {          𝐴𝑐
                      area_plausibility(𝑐) = ⎨clip01 ( 𝐴min ),         𝐴𝑐 < 𝐴min ,
                                             {clip (1 − 𝐴𝑐 −𝐴max ) ,   𝐴𝑐 > 𝐴max .
                                             ⎩    01         𝐴ref

Direction: higher is better.
Biological interpretation: true mothers should not be tiny fragments or extremely large non-cell objects.


7. Image-neck and corridor features
The neck-corridor family tests whether the image contains evidence of a locally easier crossing through the
candidate’s bud-facing membrane sector.
The input image is edge-enhanced brightfield. The feature treats strong edge intensity as a higher membrane-
crossing cost.

7.1 Birth line-of-sight occlusion
At birth, a line is sampled from the candidate boundary point closest to the bud to the bud centroid. The
blocker mask is the union of all other cell masks in the frame, excluding the candidate and excluding the bud
mask itself.

line_of_sight_blocked_fraction
                                                         #{line samples inside blocker mask}
                  line_of_sight_blocked_fraction(𝑐) =                                        .
                                                                #{valid line samples}

Direction: lower is better.
Biological interpretation: the path from candidate boundary to bud should not pass through unrelated cells.


line_of_sight_clear_fraction
              line_of_sight_clear_fraction(𝑐) = clip01 (1 − line_of_sight_blocked_fraction(𝑐)).

Direction: higher is better.
Caution: this feature is often tie-prone, because many candidates may have a fully clear line of sight.

7.2 Corridor crossing geometry
For a frame 𝑡, with current or fallback bud centroid 𝑝𝑡 , find the bud-facing boundary point and normal:


                                              𝑞 ∗ (𝑐, 𝑡) = arg min ‖𝑞 − 𝑝𝑡 ‖2 ,
                                                                 𝑞∈𝜕𝐶𝑐,𝑡


                                                              𝑞 ∗ (𝑐, 𝑡) − 𝜇(𝐶𝑐,𝑡 )
                                                 𝑛𝑐 (𝑡) =                            .
                                                            ‖𝑞 ∗ (𝑐, 𝑡) − 𝜇(𝐶𝑐,𝑡 )‖2

A bud-facing crossing segment is sampled from inside the candidate to outside the candidate:


                                   ℓbud (𝑠) = 𝑞 ∗ (𝑐, 𝑡) + 𝑠𝑛𝑐 (𝑡),      𝑠 ∈ [−𝑟inner , 𝑟outer ].

Defaults:
  • 𝑟inner = 5 px;
  • 𝑟outer = 8 px;
  • tube half-width = 2 px;
  • samples per pixel = 1.5.
The implementation samples a narrow tube around this segment using perpendicular offsets.

7.3 Corridor cost
For the bud-facing tube, the cost is the 90th percentile of image intensities:


                                costbud (𝑐, 𝑡) = 𝑄0.90 {𝐼𝑡 (𝑦, 𝑥) ∶ (𝑦, 𝑥) ∈ Tubebud (𝑐, 𝑡)}.

The 90th percentile is used because a membrane barrier is expected to appear as a local high-intensity ridge; a
mean could dilute this signal with cytoplasmic/background samples.
The occluded fraction is

                                                 #{tube samples inside other-cell masks}
                               occbud (𝑐, 𝑡) =                                           .
                                                           #{tube samples}

7.4 Reference membrane costs
Reference crossings are sampled on the same candidate at angular offsets


                                     Δ𝜃 ∈ {−120∘ , −90∘ , −60∘ , 60∘ , 90∘ , 120∘ , 180∘ }.

For each direction, the ray from the candidate centroid is followed to the last inside-mask boundary point, and
the same tube crossing cost is computed. Reference crossings are discarded if heavily occluded:

                                                            occref > 0.35.

At least two valid references are required. The reference cost is the median:

                                          costref (𝑐, 𝑡) = median𝑗 costref,𝑗 (𝑐, 𝑡).

This corrects for frame brightness, local image contrast, candidate-specific membrane intensity, and cell size.


7.5 Corridor ease
The raw ease is

                                                                   costbud (𝑐, 𝑡)
                                  easeraw (𝑐, 𝑡) = clip01 (1 −                       ).
                                                                  costref (𝑐, 𝑡) + 𝜖

Occlusion discount is

                                                                      occbud (𝑐, 𝑡)
                                  discountocc (𝑐, 𝑡) = clip01 (1 −                  ),
                                                                        occmax

with occmax = 0.35.
The final frame-level ease is

                                ease(𝑐, 𝑡) = clip01 (easeraw (𝑐, 𝑡) discountocc (𝑐, 𝑡)) .

A frame is valid if the bud-facing cost is measurable, at least two reference crossings are available, and the
bud-facing occlusion is below the occlusion limit.

7.6 Temporal window
Neck features are computed from birth through a short post-bud window:


                                                𝑡 = 𝑡𝑏 , … , 𝑡𝑒 + 𝐹post ,

where neck_window_post_frames = 4 by default. If the bud mask is no longer present after the event ends,
the birth bud centroid is used as the fixed bud-site reference.

7.7 Aggregated neck features
neck_corridor_ease_mean
                                neck_corridor_ease_mean(𝑐) = mean𝑡 ease(𝑐, 𝑡).

Direction: higher is better.

neck_corridor_ease_max
                                  neck_corridor_ease_max(𝑐) = max ease(𝑐, 𝑡).
                                                                            𝑡


Direction: higher is better.
This became a useful single-feature predictor in the current v2 experiments.

neck_corridor_persistent_fraction
With threshold 𝜏neck = 0.10 by default,

                        neck_corridor_persistent_fraction(𝑐) =         ∑ 1[ease(𝑐, 𝑡) > 𝜏neck ].
                                                                     𝑁 𝑡

Direction: higher is better.

neck_corridor_occluded_fraction_mean
                         neck_corridor_occluded_fraction_mean(𝑐) = mean𝑡 occbud (𝑐, 𝑡).

Direction: biologically lower is better, although the raw value is exported.





neck_corridor_valid_frame_fraction
                          neck_corridor_valid_frame_fraction(𝑐) =       ∑ valid(𝑐, 𝑡).
                                                                      𝑁 𝑡

Direction: higher means the neck-corridor measurement is more available and reliable.

early_neck_corridor_ease_mean
                         early_neck_corridor_ease_mean(𝑐) = mean𝑡∈𝑇𝑒early ease(𝑐, 𝑡).

Direction: higher is better.

post_birth_neck_corridor_ease_mean
                       post_birth_neck_corridor_ease_mean(𝑐) = mean𝑡>𝑡𝑒 ease(𝑐, 𝑡).

Direction: higher is better.
Biological interpretation: a neck or cortical discontinuity may persist after the bud mask disappears.

neck_corridor_cost_mean
                               neck_corridor_cost_mean(𝑐) = mean𝑡 costbud (𝑐, 𝑡).

Direction: lower is generally better, but raw cost should be interpreted relative to reference cost.

neck_reference_cost_mean
                               neck_reference_cost_mean(𝑐) = mean𝑡 costref (𝑐, 𝑡).

Context feature: typical membrane crossing cost for this candidate.

neck_reference_n_valid_mean
                        neck_reference_n_valid_mean(𝑐) = mean𝑡 𝑁valid references (𝑐, 𝑡).

Validity feature: how many reference sectors were usable.


7.8 Candidate deformation features
This family captures local bud-facing shape change of the candidate boundary around birth. The implementation
computes frame-wise local deformation/shape descriptors and then aggregates them over pre-birth and early
post-birth windows.

Frame-level local deformation
For frame 𝑡, let 𝑟sector (𝑐, 𝑡) be a robust (median) radial distance of boundary pixels in a bud-facing angular
sector, and let 𝑟ref (𝑐, 𝑡) be the median radial distance over reference boundary pixels outside that sector. The
local deformation score is

                                                 𝑟sector (𝑐, 𝑡) − 𝑟ref (𝑐, 𝑡)
                      deform_local(𝑐, 𝑡) =                                      .
                                                   𝑟ref (𝑐, 𝑡) + 𝜖

Interpretation:
  • deform_local > 0: local protrusion at the bud-facing side;
  • deform_local < 0: local indentation/flattening at the bud-facing side.

Temporal windows
With defaults from `interpretable_v2.py`:
  • pre-birth window: `deformation_pre_frames = 4`
  • early window: first `deformation_post_frames = 4` frames from birth.

Shape descriptors at frame 𝑡
From candidate geometry the implementation computes:
  • circularity(𝑐, 𝑡)
  • axis_ratio(𝑐, 𝑡) = major_axis / minor_axis
  • major_axis_bud_alignment(𝑐, 𝑡): absolute alignment of candidate major axis with the candidate→bud direction.

Key aggregated deformation features
deform_local_birth
                                    deform_local_birth(𝑐) = deform_local(𝑐, 𝑡𝑏 ).
Direction: generally higher is supportive.

deform_local_pre_mean, deform_local_early_mean
                                    pre_mean(𝑐) = mean𝑡∈pre deform_local(𝑐, 𝑡)
                                  early_mean(𝑐) = mean𝑡∈early deform_local(𝑐, 𝑡)
Direction: contextual/supportive (especially early_mean).

deform_local_pre_to_birth_delta, deform_local_pre_to_early_delta
                     pre_to_birth_delta(𝑐) = deform_local_birth(𝑐) − deform_local_pre_mean(𝑐)
                     pre_to_early_delta(𝑐) = deform_local_early_mean(𝑐) − deform_local_pre_mean(𝑐)
Direction: higher is generally supportive (increase from baseline).

deform_local_max, deform_local_slope
                               deform_local_max(𝑐) = max𝑡 deform_local(𝑐, 𝑡)
                             deform_local_slope(𝑐) = linear slope over valid-frame sequence.
Direction: contextual.

deform_local_roughness_birth, deform_local_roughness_pre_to_early_delta
Uses local boundary roughness in the same bud-facing sector at birth and its pre→early change.
Direction: contextual/supportive when paired with contact evidence.

shape_circularity_birth, shape_circularity_drop_pre_to_early
                     circularity_drop_pre_to_early = meanpre(circularity) − meanearly(circularity)
Direction: contextual/supportive (drop can indicate local remodeling).

shape_axis_ratio_birth, shape_axis_ratio_pre_to_early_delta
Tracks anisotropy at birth and pre→early change.
Direction: contextual/supportive.

shape_major_axis_bud_alignment_birth, shape_major_axis_bud_alignment_early_mean,
shape_major_axis_bud_alignment_pre_to_early_delta
Quantifies whether the major axis is aligned with bud direction at birth/early and how alignment changes.
Direction: contextual/supportive.

deform_local_bud_area_corr, deform_local_bud_area_corr_valid
Correlation between deform_local(𝑐, 𝑡) and bud area over valid, bud-present frames:
  • deform_local_bud_area_corr: correlation value;
  • deform_local_bud_area_corr_valid: validity flag (enough frames).
Direction: contextual/supportive.

candidate_deformation_valid_fraction
Fraction of analyzed frames where deformation measurement was valid.
Direction: validity indicator (higher = more trustworthy deformation evidence).


8. Complete feature list by family
The following list summarizes every exported feature. It is written as a list rather than a table so that long
feature names remain readable in the PDF.

8.1 Contact / geometry
  • early_bud_overlap_mean - higher is better. Mean early bud-candidate overlap.
  • early_bud_overlap_max - higher is better. Strongest early overlap frame.
  • early_bud_overlap_positive_fraction - higher is better, but tie-prone. Fraction of early frames with
    any overlap.
  • lifetime_bud_overlap_mean - higher is better. Mean overlap over the full bud lifetime.
  • lifetime_bud_overlap_max - higher is better. Strongest overlap over the full bud lifetime.
  • lifetime_bud_overlap_positive_fraction - higher is better, but tie-prone. Fraction of bud lifetime
    with any overlap.
  • birth_band_overlap - higher is better. Bud lies in the candidate boundary band at birth.
  • early_band_overlap_mean - higher is better. Early bud overlap with the candidate cortex.
  • birth_boundary_distance_norm - higher is better. Bud centroid is close to the candidate boundary at
    birth.
  • early_boundary_distance_mean_norm - higher is better. Average early boundary closeness.
  • early_boundary_distance_min_norm - higher is better. Closest early approach to the candidate bound-
    ary.
  • boundary_distance_slope_norm - contextual. Positive slope means the bud moves farther from the
    candidate boundary over time.


  • early_close_then_separating - higher is better. Combines early closeness with later separation.
  • centroid_proximity_norm - higher is better. Candidate centroid is near the bud centroid.
  • contact_support - higher is better. Composite early physical contact score.

8.2 Motion
  • motion_validity - validity feature. Indicates whether motion is measurable and not dominated by jitter.
  • relative_outward_motion_support - higher is better. Bud moves outward along the local candidate
    boundary normal.
  • relative_inward_motion_contradiction - lower is better. Bud moves inward toward the candidate,
    contradicting emergence from that cell.
  • relative_tangential_motion_norm - contextual. Bud moves along the candidate boundary rather than
    directly outward.
  • bud_motion_magnitude_norm - contextual. Amount of measurable bud motion.
  • candidate_motion_magnitude_norm - contextual. Amount of candidate movement or segmentation jit-
    ter.
  • relative_motion_magnitude_norm - contextual. Bud motion after subtracting candidate motion.
  • motion_boundary_normal_y - contextual. Y component of the bud-facing local normal.
  • motion_boundary_normal_x - contextual. X component of the bud-facing local normal.

8.3 Mother plausibility
  • mother_age_norm - higher is generally better. Candidate track is old enough to be a plausible mother.
  • candidate_too_young_penalty - lower is better. Candidate track is too young relative to the maturity
    reference.
  • candidate_area_birth_norm - contextual. Candidate area relative to the reference mature-cell size.
  • candidate_area_plausibility - higher is better. Candidate size lies inside the plausible mother-cell
    range.

8.4 Image neck / corridor
  • neck_corridor_ease_mean - higher is better. Mean low-cost bud-facing membrane corridor.
  • neck_corridor_ease_max - higher is better. Strongest frame of neck-corridor evidence.
  • neck_corridor_persistent_fraction - higher is better. Fraction of frames where corridor ease exceeds
    the persistence threshold.
  • neck_corridor_occluded_fraction_mean - biologically lower is better, exported as raw diagnostic value.
    Mean occlusion of the bud-facing corridor by unrelated cells.
  • neck_corridor_valid_frame_fraction - validity feature. Fraction of frames where neck corridor mea-
    surement is valid.
  • early_neck_corridor_ease_mean - higher is better. Early neck-corridor evidence.
  • post_birth_neck_corridor_ease_mean - higher is better. Neck-corridor evidence after the bud mask
    disappears.
  • neck_corridor_cost_mean - lower/contextual. Raw bud-facing edge barrier cost.
  • neck_reference_cost_mean - contextual. Typical reference membrane crossing cost for the same candi-
    date.
  • neck_reference_n_valid_mean - validity feature. Number of usable reference sectors.
  • line_of_sight_blocked_fraction - lower is better. Direct candidate-bud line is blocked by unrelated
    cells.
  • line_of_sight_clear_fraction - higher is better. Direct candidate-bud line is unobstructed.

8.5 Candidate deformation
  • candidate_deformation_valid_fraction - validity feature. Fraction of analyzed frames where local defor-
    mation statistics were valid.
  • deform_local_birth - higher is generally supportive. Local bud-facing protrusion at birth relative to
    candidate reference boundary radius.
  • deform_local_pre_mean - contextual baseline. Mean local deformation in the pre-birth window.
  • deform_local_early_mean - higher is generally supportive. Mean local deformation in the early post-
    birth window.
  • deform_local_pre_to_birth_delta - higher is generally supportive. Birth deformation minus pre-birth
    baseline.
  • deform_local_pre_to_early_delta - higher is generally supportive. Early deformation minus pre-birth
    baseline.
  • deform_local_max - contextual/supportive. Maximum local deformation over the analyzed window.
  • deform_local_slope - contextual. Linear trend in local deformation over time.
  • deform_local_roughness_birth - contextual. Boundary roughness in the bud-facing sector at birth.
  • deform_local_roughness_pre_to_early_delta - contextual/supportive. Change in local boundary rough-
    ness from pre-birth to early post-birth.
  • shape_circularity_birth - contextual. Candidate circularity at birth.
  • shape_circularity_drop_pre_to_early - contextual/supportive. Drop in circularity from pre-birth to early
    post-birth.
  • shape_axis_ratio_birth - contextual. Major/minor axis ratio at birth.
  • shape_axis_ratio_pre_to_early_delta - contextual/supportive. Change in axis ratio from pre-birth to early
    post-birth.
  • shape_major_axis_bud_alignment_birth - contextual/supportive. Alignment of candidate major axis with
    bud direction at birth.
  • shape_major_axis_bud_alignment_early_mean - contextual/supportive. Mean early major-axis alignment
    with bud direction.
  • shape_major_axis_bud_alignment_pre_to_early_delta - contextual/supportive. Change in major-axis to
    bud-direction alignment from pre-birth to early post-birth.
  • deform_local_bud_area_corr - contextual/supportive. Correlation between local deformation and bud
    area growth on valid bud-present frames.
  • deform_local_bud_area_corr_valid - validity flag. Indicates whether the deformation-area correlation is
    supported by enough valid frames.

8.6 Stable feature subset used by stable_v3
The model setting `stable_features_v3` (defined in `mother_assignment.models.feature_sets`) uses a curated
subset of the full feature table intended to be robust across movies while preserving interpretable biology.

Code definition:
  • `stable_features_v3 = no_orientation_plus_deformation_clean_v3`
  • `no_orientation_plus_deformation_clean_v3 = no_orientation_v2 + deformation_clean_v3_only`
  • total size: 48 features.

Practical meaning:
  • Includes all contact/geometry features (15), all mother-plausibility features (4), and all image-neck
    features (12).
  • Includes motion features except absolute orientation components:
      – `motion_boundary_normal_x`
      – `motion_boundary_normal_y`
  • Adds a curated 10-feature deformation subset (`deformation_clean_v3_only`):
      – `deform_local_birth`
      – `deform_local_pre_mean`
      – `deform_local_roughness_pre_to_early_delta`
      – `shape_axis_ratio_pre_to_early_delta`
      – `shape_major_axis_bud_alignment_early_mean`
      – `shape_major_axis_bud_alignment_birth`
      – `deform_local_roughness_birth`
      – `shape_major_axis_bud_alignment_pre_to_early_delta`
      – `deform_local_bud_area_corr`
      – `shape_circularity_drop_pre_to_early`

Short rationale:
  • keep strongest geometry/plausibility/neck signals;
  • remove orientation-sensitive features that can encode movie/camera bias;
  • retain deformation terms that captured consistent local shape-change evidence in v3 experiments.


9. Missing-value and validity behavior
The implementation uses conservative missing-data defaults:
  • missing overlap or band measurements contribute 0;
  • missing boundary distances default to the distance reference when a mean closeness is needed;
  • invalid or unavailable motion gives zero support and zero contradiction;
  • invalid or unavailable neck measurements give zero ease and zero validity;
  • if no neck occlusion values exist, neck_corridor_occluded_fraction_mean defaults to 1.0.
This prevents missing measurements from becoming strong positive evidence. Explicit validity features are
included so the classifier can learn whether a measurement is trustworthy.


10. Experimental interpretation
Recent experiments with this feature set showed:
  1. Contact and boundary geometry are the core signal.                        The strongest single features
     were early_boundary_distance_min_norm, birth_boundary_distance_norm, contact_support,
     birth_band_overlap, and early_band_overlap_mean.
  2. Mother plausibility is useful as a soft prior. Age and area features improve ranking, but hard age
     filtering can remove true mothers because track age is affected by tracking fragmentation.
  3. The new neck-corridor feature is informative. neck_corridor_ease_max entered the top feature
     list and the image-neck feature family improved multivariate model performance.
  4. Motion is weak alone. Motion-only models performed poorly. Motion is biologically meaningful,
     but centroid-derived motion remains noisy. It should be treated as auxiliary evidence, especially as a
     contradiction cue.
  5. Line of sight is mostly a validity cue. It can have high apparent top-rank rates because many
     candidates tie at zero occlusion or full clarity. Pairwise win rate is a better measure of discriminative
     value.
  6. Deformation is useful as contextual, shape-aware evidence. Local protrusion and pre-to-early deltas
     can strengthen ranking when contact geometry is ambiguous, but deformation features should be read
     together with validity flags and not as standalone hard rules.


11. Candidate-set implications
Top-K analysis on the current annotated dataset found that the manually annotated mother was present in:
  • top 2 candidates for 269 / 302 events;
  • top 3 candidates for 299 / 302 events;
  • top 4 candidates for 302 / 302 events.
Thus, for the current annotated dataset, a top-four shortlist retained the true mother for all annotated events.
This supports using max_candidates = 4 for fast development runs, especially when image-neck features are
expensive. For conservative final evaluation, max_candidates = 8 remains useful.


12. Recommended model interpretation
A compact interpretable model is


                            contact geometry + mother plausibility + neck corridor.

The full interpretable model is


      contact geometry + motion + mother plausibility + image-neck corridor + deformation.

In the latest experiments, logistic regression with all features achieved the strongest leave-one-movie-out perfor-
mance, while a compact top-four / area-plausibility filtered model provides a faster and still biologically clean
alternative.




