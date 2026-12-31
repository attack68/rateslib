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

from typing import TYPE_CHECKING
import matplotlib.dates as mdates
from matplotlib import pyplot as plt
from datetime import datetime

if TYPE_CHECKING:
    from typing import Any


def plot(obj, *args: Any, labels: list[str] | None = None, **kwargs: Any):
    data = obj.plot(*args, **kwargs)
    labels_: list[str] = [] if labels is None else labels
    fig, ax = plt.subplots(1, 1)
    lines = []
    for x_i, y_i in data:
        (line,) = ax.plot(x_i, y_i)
        lines.append(line)
    if len(labels_) == len(lines):
        ax.legend(lines, labels_)

    ax.grid(True)
    if isinstance(x_i[0], datetime):
        years = mdates.YearLocator()  # type: ignore[no-untyped-call]
        months = mdates.MonthLocator()  # type: ignore[no-untyped-call]
        yearsFmt = mdates.DateFormatter("%Y")  # type: ignore[no-untyped-call]
        ax.xaxis.set_major_locator(years)
        ax.xaxis.set_major_formatter(yearsFmt)
        ax.xaxis.set_minor_locator(months)
        fig.autofmt_xdate()
    return fig, ax, lines
