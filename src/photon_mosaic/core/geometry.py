"""Helpers for the per-field ``geometry`` metadata carried by :class:`BaseImaging`.

Multi-field (e.g. mesoscope) acquisitions attach a lateral-placement dictionary to each field's
:class:`BaseImaging` via its :attr:`~photon_mosaic.core.baseimaging.BaseImaging.geometry` attribute
(see that property for the conventional keys). This module reads across a collection of such fields:
:func:`geometry_table` tabulates their placement. The setter only warns on unknown keys; checking value
types and array shapes is intended to live here and will be added alongside.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from .baseimaging import BaseImaging

if TYPE_CHECKING:
    import pandas as pd


def geometry_table(imagings: Sequence[BaseImaging]) -> pd.DataFrame | list[dict]:
    """Tabulate the per-field geometry of a collection of imaging fields, one row per field.

    Pixel shape, plane count, frame count and sampling frequency are read from each field itself;
    identity (``name``, ``uuid``, ``roi_index``), ``reference_frame`` and lateral placement in micrometers
    (``center_xy_um``, ``size_xy_um``, split into x and y columns) from its ``geometry`` dict. The row
    ``index`` is the field's position in ``imagings``. Fields with no geometry get null geometry columns.

    Parameters
    ----------
    imagings : Sequence[BaseImaging]
        The imaging fields to tabulate.

    Returns
    -------
    pandas.DataFrame | list[dict]
        A ``pandas.DataFrame`` if pandas is available, otherwise a list of row dicts.
    """
    rows = []
    for index, imaging in enumerate(imagings):
        geometry = imaging.geometry or {}
        center_x_um, center_y_um = geometry.get("center_xy_um") or (None, None)
        size_x_um, size_y_um = geometry.get("size_xy_um") or (None, None)
        height, width = imaging.shape[:2]
        rows.append(
            dict(
                index=index,
                name=geometry.get("name"),
                uuid=geometry.get("uuid"),
                roi_index=geometry.get("roi_index"),
                height=height,
                width=width,
                num_planes=imaging.num_planes,
                num_frames=imaging.get_total_frames(),
                sampling_frequency=round(imaging.sampling_frequency, 4),
                reference_frame=geometry.get("reference_frame"),
                center_x_um=center_x_um,
                center_y_um=center_y_um,
                size_x_um=size_x_um,
                size_y_um=size_y_um,
            )
        )
    try:
        import pandas as pd

        return pd.DataFrame(rows)
    except ImportError:
        # Fall back to a plain list of row dicts when pandas is unavailable.
        return rows
