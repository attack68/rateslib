#
# Dual-licensed: Free Educational Licence or Paid Commercial Licence (commercial/professional use)
# Source-available, not open source.
#
# See LICENSE and https://rateslib.com/py/en/latest/i_licence.html for details,
# and/or contact info (at) rateslib (dot) com
####################################################################################################

import abc


# NOTE: MetricsTrait must be manually registered to pyo3 pyclass structures that implement `Metrics`
class MetricsTrait(abc.ABC):
    """
    Indicator class for objects that convert into `Arc<dyn Metrics>` in the Rust code.

    For more info see :rust:`Metrics Trait <instruments/traits/trait.Metrics.html>` and :class:`~rateslib.trait_protocols.Metrics`.

    This class provides no methods directly and only serves as a flag to allow Python `isinstance`
    checks for all constructed classes which implement the Rust `Metrics` trait.

    .. rubric:: Examples

    .. ipython:: python
       :suppress:

       from rateslib.instruments import Fee, MetricsTrait
       from datetime import datetime as dt

    .. ipython:: python

       fee = Fee(effective=dt(2000, 1, 1))
       isinstance(fee, MetricsTrait) # True

    This class can be registered to custom, user defined *instrument* classes in the following way:

    .. code-block:: python

       MetricsTrait.register(UserClass)
       isinstance(UserClass, MetricsTrait) # True

    """

    pass


__all__ = ["MetricsTrait"]
