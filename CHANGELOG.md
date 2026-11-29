# ModelingToolkitNeuralNets v3

## Breaking changes

  - `NeuralNetworkBlock` now stores the Lux model in a single callable parameter,
    `lux_apply`, like `SymbolicNeuralNetwork`. The `lux_model` and `T` parameters were
    removed and the equation is now `outputs ~ lux_apply(inputs, p)`.
    To evaluate the network outside the system, use `nn = sol.ps[sys.nn.lux_apply]`
    and call `nn(input, p)`, or get the Lux model with `get_nn_chain(sys.nn.lux_apply)`.
  - Lux 1.31.5 or newer is required, the first release that allows SimpleChains 0.5.

## Improvements

  - `NeuralNetworkBlock` now rebuilds its parameter `ComponentArray` on the storage of
    `p`, so device arrays stay on device (same as `SymbolicNeuralNetwork` since #162).
  - `get_nn_chain` now works on the `lux_apply` parameter of a `NeuralNetworkBlock`.
  - `NeuralNetworkBlock` supports layers that require real memory, including models
    converted with `ToSimpleChainsAdaptor`. It checks known dimensions at construction
    and validates the result of each generated network call before output indexing.
  - The default initializer retains its existing Enzyme shadow behavior until the
    extension API is public. In a 2 → 2 → 1 CPU probe, the parameter gradient with
    shadow creation took about 4.4 μs and 77 allocations. The experimental rule
    took about 2.35 μs and 26 allocations.

# ModelingToolkitNeuralNets v2

## Breaking changes

  - The `NeuralNetworkBlock` no longer uses `RealInputArray` & `RealOutputArray`,
    the ports are now `inputs` and `outputs` and they are normal vector variables.
