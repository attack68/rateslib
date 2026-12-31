# SPDX-License-Identifier: LicenseRef-Rateslib-Dual
#
# Copyright (c) 2026 Siffrorna Technology Limited
#
# Dual-licensed: Free Educational Licence or Paid Commercial Licence (commercial/professional use)
# Source-available, not open source.
#
# See LICENSE and https://rateslib.com/py/en/latest/i_licence.html for details,
# and/or contact info (at) rateslib (dot) com
####################################################################################################

from __future__ import annotations

from typing import Protocol


class ModelPrerequisites(Protocol):
    """
    Maintain a record of which pricing models are prerequisites of `Self`.

    The `id` of `Self` is included as a prerequisite of `Self`.

    See :rust:`Trait ModelPrerequisites <pricing_models/trait.ModelPrerequisites.html>`
    """

    def prerequisites(self) -> list[str]:
        """
        Return a list of string `id` of every pricing model which is a prerequisite of `Self`.

        The `id` of `Self` is included as a prerequisite of `Self`.
        """
        ...

    def validate_or_calibrate(self) -> None:
        """
        Perform a forced calibration of the interpolator of the pricing model, only if
        its *parameters* state and its *interpolator* state cannot be validated.

        A pricing model's state and the state of its interpolator must be aligned. In *rateslib* core, if this
        condition is not met the interpolator will be immediately calibrated so that these align, if this
        method is called.

        Any user defined custom model is free to coordinate its own architecture, and the default implementation
        for this function is to return None.
        """
        return None
