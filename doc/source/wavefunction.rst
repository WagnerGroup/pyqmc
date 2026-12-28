=================================
Wave function objects
=================================

.. py:function:: __init__()

    Initialize the wave function parameters. 
    This can be just about anything, but do not allocate walker-specific memory here. 


.. py:function:: recompute(configs)

Initialize any walker-based storage and compute the value of the wave function. 

.. py:function:: updateinternals(e,epos, mask=None)

Update any internals given that electron e moved to epos. mask is a Boolean array which allows us to update only certain walkers

.. py:function:: value()

Return logarithm of the wave function as noted in recompute()

.. py:function:: testvalue(e,epos)

Return the ratio between the current wave function and the wave function if electron e's position is replaced by epos

.. py:function:: gradient(e,epos)

Return the gradient of the log wave function.
Note that this can be called even if the internals have not been updated for electron e, if epos differs from the current position of electron e.

.. py:function:: laplacian(e,epos)

Return the laplacian Psi/ Psi. Conditions similar to gradient()

.. py:function:: pgradient()

Return the parameter gradient of Psi. 
Returns d_p \Psi/\Psi as a dictionary of numpy arrays, which correspond to the parameter dictionary.

---------------------------------
Several states: multi-wf objects
---------------------------------

A multi-wf object evaluates several states at once. It has an attribute ``nwf``
and the methods above, with a leading state axis on every result: for example,
``value()`` returns phases and log values of shape ``(nwf, nconf)`` and
``gradient(e, epos)`` returns ``(nwf, 3, nconf)``. The axis is present even when
``nwf`` is 1. A single wave function has no ``nwf`` attribute.

* ``Slater(mol, mf, states=...)`` takes a list of determinant lists, one per state.
  The orbitals are evaluated once for all states, and a spin determinant used by
  several states is computed once.
* ``MultiplyWF`` with a multi-wf factor is a multi-wf object. A single factor, such
  as a Jastrow, multiplies every state; two multi-wf factors multiply state by state
  and must have the same ``nwf``.
* ``ConcatenateWF(wfs)`` makes a multi-wf object from a list of single wave
  functions. Each is evaluated separately.
* ``SelectWF(wf, i)`` is state ``i`` of a multi-wf object as a single wave function.

:func:`pyqmc.method.sample_many.sample_overlap` takes a multi-wf object (a list of
single wave functions is wrapped in ``ConcatenateWF``). ``vmc``, ``rundmc``,
``optimize``, ``optvariance``, and ``optimize_ensemble`` take single wave functions
and raise ``ValueError`` for a multi-wf object; ``SelectWF`` gives one state for
``vmc`` and ``rundmc``. ``pgradient`` is not available for multi-wf objects.

A Jastrow-CI basis, one state per determinant, sharing the orbitals and the Jastrow:

.. code-block:: python

    from pyqmc.wf.determinant_tools import one_state_per_determinant
    from pyqmc.method.sample_many import sample_overlap, normalize
    from pyqmc.observables.accumulators_multiwf import EnergyAccumulatorMultipleWF

    states = one_state_per_determinant(determinants)
    wf = pyq.MultiplyWF(pyq.Slater(mol, mf, states=states), jastrow)
    energy = EnergyAccumulatorMultipleWF(pyq.EnergyAccumulator(mol))
    weighted, unweighted, configs = sample_overlap(wf, configs, energy)
    avg, error = normalize(weighted, unweighted)
    # avg["total"][i, j] = H_ij / sqrt(S_ii S_jj); avg["overlap"][i, j] = S_ij

.. automodule:: pyqmc.wf.concatenatewf
   :members:

----------------------
Slater determinant
----------------------

.. automodule:: pyqmc.wf.slater
   :members:
   

----------------------
Jastrow factor
----------------------

.. automodule:: pyqmc.wf.jastrowspin
   :members:
 

----------------------
Three body jastrow factor
----------------------

.. automodule:: pyqmc.wf.three_body_jastrow
   :members:


----------------------
Geminal jastrow factor
----------------------

.. automodule:: pyqmc.wf.geminaljastrow
   :members:


----------------------
Multipy wave function
----------------------

.. automodule:: pyqmc.wf.multiplywf
   :members:
