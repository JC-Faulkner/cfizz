"""
Visualization module for cfizz package.

Functions for creating publication-quality Hi-C visualizations.
"""

from .heatmap import (
    plot_heatmap, 
    plot_multi_heatmap,
    plot_single_heatmap,
    plot_oe_heatmap,
    get_matrix_range,
    generate_multi_heatmap,
    generate_heatmap,
)

from .compartment import (
    calculate_chromosome_data,
    plot_heatmap_with_e1,
    plot_compartment,
    slice_compartment_region,
    plot_multi_compartment,
    generate_multi_compartment,
    plot_eigenvector,
)

from .tad import (
    plot_insulation_track,
    plot_tad_heatmap_with_boundaries,
    get_tad_boundary_positions,
    create_tad_summary,
)

from .heatmap_tad_ext import (
    plot_heatmap_with_tad_boundaries,
    pcolormesh_45deg,
    add_tad_boundaries_to_heatmap,
)

from .pileup import (
    plot_multi_tad_boundary_pileup,
)

from .loop import (
    plot_multi_heatmap_with_loops,
    plot_loops, 
    plot_loop_comparison
)

from .pileup import (
    plot_pileup, 
    plot_multi_pileup, 
)

from .tracks import (
    plot_tracks,
    add_tracks_to_heatmap
)

from .distance_decay_plot import (
    plot_distance_decay_curves,
    save_decay_alpha_table,
    save_decay_comparison_table,
    save_decay_data_table,
    run_distance_decay,
    DEFAULT_SAMPLE_COLORS,
)

from .layout import (
    setup_plot_style,
    setup_ratio_colormap,
    calculate_heatmap_layout,
    calculate_heatmap_with_tracks_layout,
    calculate_rotated_heatmap_layout,
    setup_axes,
    add_coordinate_labels,
    add_rotated_coordinate_labels,
    setup_colorbar,
    setup_horizontal_colorbar,
    log2_and_mask,
    log10_and_mask,
    mask_diagonal,
    save_figure,
    generate_output_filename,
    save_figure_multi_format,
)

__all__ = [
    # Heatmap
    "plot_heatmap",
    "plot_multi_heatmap",
    "plot_single_heatmap",
    "plot_oe_heatmap",
    "get_matrix_range",
    "generate_multi_heatmap",
    "generate_heatmap",
    # Compartment
    "calculate_chromosome_data",
    "plot_heatmap_with_e1",
    "plot_compartment",
    "slice_compartment_region",
    "plot_multi_compartment",
    "generate_multi_compartment",
    "plot_eigenvector",
    # TAD
    "plot_insulation_track",
    "plot_tad_heatmap_with_boundaries",
    "get_tad_boundary_positions",
    "create_tad_summary",
    # TAD 热图扩展
    "plot_heatmap_with_tad_boundaries",
    "pcolormesh_45deg",
    "add_tad_boundaries_to_heatmap",
    # TAD pileup
    "plot_multi_tad_boundary_pileup",
    # Loop
    "plot_loops",
    "plot_loop_comparison",
    "plot_multi_heatmap_with_loops",
    # Pileup
    "plot_pileup",
    "plot_multi_pileup",
    # Tracks
    "plot_tracks",
    "add_tracks_to_heatmap",
    "setup_plot_style",
    "setup_ratio_colormap",
    "calculate_heatmap_layout",
    "calculate_heatmap_with_tracks_layout",
    "calculate_rotated_heatmap_layout",
    "setup_axes",
    "add_coordinate_labels",
    "add_rotated_coordinate_labels",
    "setup_colorbar",
    "setup_horizontal_colorbar",
    "log2_and_mask",
    "log10_and_mask",
    "mask_diagonal",
    "save_figure",
    "generate_output_filename",
    "save_figure_multi_format",
    # Distance decay
    "plot_distance_decay_curves",
    "save_decay_alpha_table",
    "save_decay_comparison_table",
    "save_decay_data_table",
    "run_distance_decay",
    "DEFAULT_SAMPLE_COLORS",
]
