//! Strongly typed IDs used inside the PDE schema.

macro_rules! define_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub u32);

        impl $name {
            pub const fn new(index: u32) -> Self {
                Self(index)
            }
        }
    };
}

define_id!(
    /// Identifier of a declared field.
    FieldId
);
define_id!(
    /// Identifier of a declared parameter.
    ParamId
);
define_id!(
    /// Identifier of a declared vector group (a named tuple of scalar fields).
    VectorId
);
