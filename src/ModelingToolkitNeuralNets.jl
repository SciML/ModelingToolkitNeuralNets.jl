module ModelingToolkitNeuralNets

using ModelingToolkitBase: @parameters, @variables, System, t_nounits, getdefault,
    getmetadata
using IntervalSets: var".."
using Symbolics: Symbolics
using SymbolicUtils: unwrap
using LuxCore: initialparameters, stateless_apply, outputsize
using Lux: Lux
using Random: Xoshiro
using ComponentArrays: ComponentArray, getaxes, getdata
using PrecompileTools: @compile_workload, @setup_workload
using SciMLPublic: @public

export NeuralNetworkBlock, SymbolicNeuralNetwork, @SymbolicNeuralNetwork, multi_layer_feed_forward, get_network

include("utils.jl")

# Functionality for accessing various neural network-related parameter properties.
include("nn_par_accessors.jl")

@public isneuralnetwork, isneuralnetworkps, get_nn_chain

"""
    NeuralNetworkBlock(; n_input = 1, n_output = 1,
        chain = multi_layer_feed_forward(n_input, n_output),
        rng = Xoshiro(0),
        init_params = initialparameters(rng, chain),
        eltype = Float64,
        name)
    NeuralNetworkBlock(n_input, n_output = 1; kwargs...)

Create a ModelingToolkit component system that evaluates a Lux neural network.

# Arguments

  - `n_input`: Number of scalar inputs accepted by the network.
  - `n_output`: Number of scalar outputs produced by the network.

# Keyword Arguments

  - `chain`: Lux model to call from the generated symbolic equations.
  - `rng`: Random number generator used to initialize parameters and query the Lux output size.
  - `init_params`: Initial Lux parameter container. It is flattened into the tunable
    parameter vector `p`.
  - `eltype`: Element type used for the stored `ComponentArray` parameter values.
  - `name`: Required ModelingToolkit component name.

Dimension errors that Lux can infer are reported at construction. Value-dependent
layers that require concrete inputs are validated when the network is evaluated.

# Returns

A `System` with input variables `inputs`, output variables `outputs`, tunable
network parameters `p`, and the non-tunable callable parameter `lux_apply`, which
stores the Lux model (see [`get_network`](@ref)).

# Examples

```julia
using Lux, ModelingToolkitBase, ModelingToolkitNeuralNets, Random

chain = multi_layer_feed_forward(2, 1; width = 8, depth = 2)
@named nn = NeuralNetworkBlock(2, 1; chain, rng = Xoshiro(0))

length(nn.inputs) == 2
length(nn.outputs) == 1
```
"""
function NeuralNetworkBlock(;
        n_input = 1, n_output = 1,
        chain = multi_layer_feed_forward(n_input, n_output),
        rng = Xoshiro(0),
        init_params = initialparameters(rng, chain),
        eltype = Float64,
        name
    )
    ca = ComponentArray{eltype}(init_params)
    wrapper = StatelessApplyWrapper{typeof(chain), typeof(ca), Int}(chain, Int(n_output))
    default_p = Vector(ca)

    @parameters p[1:length(ca)] = default_p [tunable = true, neuralnetworkps = true]
    @parameters (lux_apply::typeof(wrapper))(..)[1:n_output] = wrapper [tunable = false, neuralnetwork = true]

    @variables inputs(t_nounits)[1:n_input] [input = true]
    @variables outputs(t_nounits)[1:n_output] [output = true]

    expected_outsz = _try_outputsize(chain, inputs, rng)
    if expected_outsz === nothing
        fixed_width = _fixed_output_width(chain)
        if fixed_width !== nothing
            fixed_width == n_output ||
                throw(DimensionMismatch("The Lux network has $fixed_width outputs, but n_output is $n_output"))
        elseif chain isa Lux.SimpleChainsLayer
            # SimpleChains computes output dimensions from its layers and input shape.
            probe_output = _probe_concrete_output(wrapper, eltype, n_input, default_p)
            probe_output === nothing || _check_output_shape(something(probe_output), wrapper.n_output)
        end
    else
        msg = "The outputsize of the given Lux network ($expected_outsz) does not match `n_output = $n_output`"
        @assert n_output == expected_outsz msg
    end

    eqs = [outputs ~ lux_apply(inputs, p)]

    ude_comp = System(
        eqs, t_nounits, [inputs, outputs], [lux_apply, p]; name
    )
    return ude_comp
end

# Lux computes `outputsize` by propagating nil arrays through the model, which fails for
# layers that need real memory, such as `SimpleChainsLayer`. Only that pointer conversion
# failure calls for a concrete probe.
function _try_outputsize(chain, x, rng)
    return try
        only(outputsize(chain, x, rng))
    catch e
        e isa ErrorException &&
            startswith(e.msg, "conversion to pointer not defined for Lux.NilSizePropagation.NilArray{") ||
            rethrow()
        nothing
    end
end

_fixed_output_width(::Any) = nothing
_fixed_output_width(layer::Lux.Dense) = _num_layer_outputs(layer)
function _fixed_output_width(chain::Lux.Chain)
    return isempty(chain.layers) ? nothing : _fixed_output_width(last(chain.layers))
end

function _probe_concrete_output(wrapper, eltype, n_input, p)
    input = zeros(eltype, n_input)
    return try
        Some(_apply_network(wrapper, input, p))
    catch e
        # A synthetic input can fail during evaluation of a user-supplied activation.
        # Dimension inference and the actual generated call report their own errors.
        e isa Union{InterruptException, OutOfMemoryError, StackOverflowError} &&
            rethrow()
        nothing
    end
end

# added to avoid a breaking change from moving n_input & n_output in kwargs
# https://github.com/SciML/ModelingToolkitNeuralNets.jl/issues/32
function NeuralNetworkBlock(n_input, n_output = 1; kwargs...)
    return NeuralNetworkBlock(; n_input, n_output, kwargs...)
end

"""
    SymbolicNeuralNetwork(; n_input = 1, n_output = 1,
        chain = multi_layer_feed_forward(n_input, n_output),
        rng = Xoshiro(0),
        init_params = Lux.initialparameters(rng, chain),
        nn_name =  :NN,
        nn_p_name = :p,
        eltype = Float64)

Create a callable symbolic neural-network parameter and a symbolic parameter vector.

# Keyword Arguments

  - `n_input`: Number of scalar entries expected in the network input vector.
  - `n_output`: Number of scalar entries returned by the network.
  - `chain`: Lux model represented by the returned callable parameter.
  - `rng`: Random number generator used to initialize Lux parameters.
  - `init_params`: Initial Lux parameter container. It is flattened into the returned
    symbolic parameter vector.
  - `nn_name`: Symbol used as the callable neural-network parameter name.
  - `nn_p_name`: Symbol used as the neural-network parameter-vector name.
  - `eltype`: Element type used for the stored `ComponentArray` parameter values.

# Returns

A tuple `(NN, p)` where `NN(input, p)` is a symbolic callable parameter and `p`
is a symbolic vector containing the flattened neural-network parameters.

# Interface

`NN(input, p)` expects `input` to have length `n_input` and `p` to have the same
length as the flattened `init_params`. The returned symbolic expression has
length `n_output`. Use [`get_network`](@ref) on the default value of `NN` to
recover the underlying Lux model.

# Examples

```julia
using Lux, ModelingToolkitBase, ModelingToolkitNeuralNets, Random

chain = multi_layer_feed_forward(2, 2; width = 4)
NN, p = SymbolicNeuralNetwork(; chain, n_input = 2, n_output = 2, rng = Xoshiro(0))

get_network(ModelingToolkitBase.getdefault(NN)) === chain
```

The returned values can be used in equations as symbolic parameters:

```julia
using ModelingToolkitBase

@variables x(t_nounits)[1:2] y(t_nounits)[1:2]
eqs = [y ~ NN(x, p)]
```
"""
function SymbolicNeuralNetwork(;
        n_input = 1, n_output = 1,
        chain = multi_layer_feed_forward(n_input, n_output),
        rng = Xoshiro(0),
        init_params = Lux.initialparameters(rng, chain),
        nn_name = :NN,
        nn_p_name = :p,
        eltype = Float64
    )
    ca = ComponentArray{eltype}(init_params)
    wrapper = StatelessApplyWrapper{typeof(chain), typeof(ca), Nothing}(chain, nothing)

    p = @parameters $(nn_p_name)[1:length(ca)] = Vector(ca) [tunable = true, neuralnetworkps = true]
    NN = @parameters ($(nn_name)::typeof(wrapper))(..)[1:n_output] = wrapper [tunable = false, neuralnetwork = true]

    return only(NN), only(p)
end

struct StatelessApplyWrapper{NN, CAT, O}
    lux_model::NN
    n_output::O
end

function _apply_network(
        wrapper::StatelessApplyWrapper{NN, CAT}, input, nn_p
    ) where {NN, CAT}
    # Rebuild the parameter ComponentArray on `nn_p`'s own storage so device
    # arrays stay on device; convert(CAT, nn_p) is only storage-lax incidentally.
    ps = ComponentArray(getdata(nn_p), getaxes(CAT))
    return stateless_apply(get_network(wrapper), input, ps)
end

function _check_output_shape(output, n_output)
    # Generated equations index each declared output using one-based indices.
    output isa AbstractVector && axes(output) == (Base.OneTo(n_output),) ||
        throw(DimensionMismatch("The Lux network must return a vector of length $n_output with one-based indices"))
    return nothing
end

function (wrapper::StatelessApplyWrapper)(
        input::AbstractArray, nn_p::AbstractVector
    )
    output = _apply_network(wrapper, input, nn_p)
    if wrapper.n_output !== nothing && input isa AbstractVector
        _check_output_shape(output, wrapper.n_output)
    end
    return output
end

function (wrapper::StatelessApplyWrapper)(input::Number, nn_p::AbstractVector)
    return wrapper([input], nn_p)
end

function Base.show(io::IO, m::MIME"text/plain", wrapper::StatelessApplyWrapper)
    printstyled(io, "LuxCore.stateless_apply wrapper for:\n", color = :gray)
    return show(io, m, get_network(wrapper))
end

"""
    get_network(wrapper)

Return the Lux model stored by a symbolic neural-network callable.

# Arguments

  - `wrapper`: A callable wrapper obtained from the default value of a neural-network
    parameter created by [`SymbolicNeuralNetwork`](@ref), or of the `lux_apply`
    parameter of a [`NeuralNetworkBlock`](@ref).

# Returns

The Lux model passed as the `chain` keyword when constructing the symbolic neural network
or the block.

# Examples

```julia
using Lux, ModelingToolkitBase, ModelingToolkitNeuralNets

chain = Lux.Chain(
    Lux.Dense(1 => 3, Lux.softplus; use_bias = false),
    Lux.Dense(3 => 1, Lux.softplus; use_bias = false),
)
NN, p = SymbolicNeuralNetwork(; chain, n_input = 1, n_output = 1)

get_network(ModelingToolkitBase.getdefault(NN)) === chain
```
"""
get_network(wrapper::StatelessApplyWrapper) = wrapper.lux_model

"""
    @SymbolicNeuralNetwork
    @SymbolicNeuralNetwork NN, p = chain
    @SymbolicNeuralNetwork NN, p = chain rng

Construct a symbolic neural network while inferring names and dimensions from the assignment.

# Arguments

  - `NN`: Left-hand-side name for the callable neural-network parameter.
  - `p`: Left-hand-side name for the flattened neural-network parameter vector.
  - `chain`: Lux chain whose first and last layers determine `n_input` and `n_output`.
  - `rng`: Optional random number generator passed to [`SymbolicNeuralNetwork`](@ref).

# Interface

The macro supports Lux chains whose first and last layers are `Lux.Dense`, because
those layers expose the input and output dimensions needed for automatic size
inference. For other layer types, call [`SymbolicNeuralNetwork`](@ref) directly
with explicit `n_input` and `n_output`.

# Examples

```julia
using Lux, ModelingToolkitNeuralNets, Random

chain = Lux.Chain(
    Lux.Dense(1 => 3, Lux.softplus; use_bias = false),
    Lux.Dense(3 => 1, Lux.softplus; use_bias = false),
)
rng = Xoshiro(0)
@SymbolicNeuralNetwork NN, p = chain rng
```
"""
macro SymbolicNeuralNetwork(expr::Expr)
    return esc(make_symbolic_nn_declaration(expr))
end

# Internal macro for creating the SymbolicNeuralNetwork declaration (as generated by the macro).
function make_symbolic_nn_declaration(expr::Expr)
    # Error checks.
    if !(Meta.isexpr(expr, :(=)) && Meta.isexpr(expr.args[1], :tuple))
        error("@SymbolicNeuralNetwork input ($expr) is erroneously formatted.")
    end
    if length(expr.args[1].args) != 2
        error("@SymbolicNeuralNetwork must have exactly two arguments on the left-hand side. Here, $(length(expr.args[1].args)) arguments were provided.")
    end

    # Extracts individual component symbols.
    nn, p = expr.args[1].args
    chain, rng = if Meta.isexpr(expr.args[2], :tuple)
        if (length(expr.args[2].args) > 2)
            error("@SymbolicNeuralNetwork accepts no more than 2 inputs on the right-hand side.")
        end
        expr.args[2].args
    else
        expr.args[2], nothing
    end

    # Constructs the output expression.
    snn_dec = :(
        ($nn, $p) = SymbolicNeuralNetwork(;
            chain = $chain, nn_name = $(QuoteNode(nn)),
            nn_p_name = $(QuoteNode(p)), n_input = ModelingToolkitNeuralNets._num_chain_inputs($chain),
            n_output = ModelingToolkitNeuralNets._num_chain_outputs($chain)
        )
    )
    if !isnothing(rng)
        push!(snn_dec.args[2].args[2].args, Expr(:kw, :rng, rng))
    end
    return snn_dec
end

# Internal functions for determining the number of NN inputs and outputs.
_num_chain_inputs(chain::Lux.Chain) = _num_layer_inputs(chain.layers[1])
_num_chain_inputs(chain) = error("@SymbolicNeuralNetwork has been provided with an input that is not a Lux.Chain.")
_num_layer_inputs(layer::Lux.Dense) = layer.in_dims
_num_layer_inputs(layer) = error("@SymbolicNeuralNetwork has been provided with a chain which first layer's type ($(typeof(layer))) is not supported for automatic input size detection. Please use the `SymbolicNeuralNetwork` function directly.")
_num_chain_outputs(chain::Lux.Chain) = _num_layer_outputs(chain.layers[end])
_num_layer_outputs(layer::Lux.Dense) = layer.out_dims
_num_layer_outputs(layer) = error("@SymbolicNeuralNetwork has been provided with a chain which last layer's type ($(typeof(layer))) is not supported for automatic output size detection. Please use the `SymbolicNeuralNetwork` function directly.")

include("precompile.jl")

# Layer types that can potentially be supported in the future.
# _num_layer_inputs(layer::Lux.Bilinear) = layer.in1_dims + layer.in2_dims
# _num_layer_inputs(layer::Lux.RNNCell) = layer.in_dims
# _num_layer_inputs(layer::Lux.LSTMCell) = layer.in_dims
# _num_layer_inputs(layer::Lux.GRUCell) = layer.in_dims

end
