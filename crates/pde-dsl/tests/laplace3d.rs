use pde_dsl::laplace3d;

#[test]
fn pde_macro_expands_laplace3d_to_expected_model() {
    assert_eq!(laplace3d(), test_support::laplace_model());
}
