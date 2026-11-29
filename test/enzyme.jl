using Test, Lux, ModelingToolkitNeuralNets, ModelingToolkit
using Enzyme: Enzyme
using StableRNGs: StableRNG

network_sum(apply, p) = sum(apply([1.0, 2.0], p))

@testset "Enzyme forward-pass parameter gradient" begin
    chain = multi_layer_feed_forward(
        2, 1; width = 2, depth = 0, activation = identity, use_bias = false,
        initial_scaling_factor = 0.25
    )
    nn = NeuralNetworkBlock(2, 1; chain, name = :nn)
    apply = ModelingToolkit.getdefault(nn.lux_apply)
    shadow = Enzyme.make_zero(apply)
    initializer = get_network(apply).layers[end].init_weight
    shadow_initializer = get_network(shadow).layers[end].init_weight
    @test initializer(StableRNG(4), 1, 2) == 0.25 * Lux.kaiming_uniform(StableRNG(4), 1, 2)
    @test iszero(shadow_initializer(StableRNG(4), 1, 2))

    # A = [1 2; 3 4], B = [2 -1], and x = [1, 2] give B*A*x = -1.
    # The column-major gradients are vec(B'*x') and A*x, respectively.
    p = [1.0, 3.0, 2.0, 4.0, 2.0, -1.0]
    dp = zeros(6)
    _, value = Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.ReverseWithPrimal), network_sum,
        Enzyme.Active, Enzyme.Duplicated(apply, shadow), Enzyme.Duplicated(p, dp)
    )
    @test value ≈ -1.0
    @test dp ≈ [2.0, -1.0, 4.0, -2.0, 5.0, 11.0]
end
