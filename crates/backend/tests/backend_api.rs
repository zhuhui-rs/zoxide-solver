use backend::{Backend, BackendError, CommBackend, CpuBackend, MemoryInfo, SerialComm};

#[test]
fn cpu_backend_alloc_download_and_view_roundtrip() {
    let backend = CpuBackend::new();
    let buffer = backend.alloc::<f64>(3).expect("alloc must succeed");
    assert_eq!(buffer.len(), 3);
    assert!(!buffer.is_empty());

    {
        let view = backend.view(&buffer).expect("view must succeed");
        assert_eq!(view.len(), 3);
        assert!(!view.is_empty());
        assert_eq!(view.as_slice(), &[0.0, 0.0, 0.0]);
        assert_eq!(view[1], 0.0);
    }

    let mut out = [9.0; 3];
    backend
        .download(&buffer, &mut out)
        .expect("download must succeed");
    assert_eq!(out, [0.0, 0.0, 0.0]);
}

#[test]
fn cpu_backend_upload_fill_copy_view_mut_and_sync() {
    let backend = CpuBackend::default();
    let src = backend
        .upload(&[1.0, 2.0, 3.0])
        .expect("upload must succeed");
    let mut dst = backend.alloc::<f64>(3).expect("alloc must succeed");

    {
        let mut view = backend.view_mut(&mut dst).expect("view_mut must succeed");
        assert_eq!(view.len(), 3);
        assert!(!view.is_empty());
        assert_eq!(view[0], 0.0);
        view[2] = 7.0;
        assert_eq!(view.as_mut_slice(), &[0.0, 0.0, 7.0]);
    }

    backend
        .fill(backend.queue(), &mut dst, 4.0)
        .expect("fill must succeed");
    assert_eq!(backend.view(&dst).unwrap().as_slice(), &[4.0, 4.0, 4.0]);

    backend
        .copy(backend.queue(), &src, &mut dst)
        .expect("copy must succeed");
    assert_eq!(backend.view(&dst).unwrap().as_slice(), &[1.0, 2.0, 3.0]);

    assert_eq!(std::mem::size_of_val(backend.queue()), 0);
    backend.sync(backend.queue()).expect("sync must succeed");
}

#[test]
fn cpu_backend_rejects_length_mismatch_errors() {
    let backend = CpuBackend::new();
    let one = backend.upload(&[1.0]).expect("upload must succeed");
    let two = backend.upload(&[2.0, 3.0]).expect("upload must succeed");
    let mut valid_out = [0.0; 2];
    backend
        .download(&two, &mut valid_out)
        .expect("matching download must succeed");
    assert_eq!(valid_out, [2.0, 3.0]);

    let mut out = [0.0; 2];
    let err = backend
        .download(&one, &mut out)
        .expect_err("download length mismatch must fail");
    assert_eq!(
        err,
        BackendError::LengthMismatch {
            expected: 1,
            actual: 2,
        }
    );
    let text = err.to_string();
    assert!(text.contains('1') && text.contains('2'), "text: {text}");

    let mut dst = backend.alloc::<f64>(2).expect("alloc must succeed");
    let err = backend
        .copy(backend.queue(), &one, &mut dst)
        .expect_err("copy length mismatch must fail");
    assert_eq!(
        err,
        BackendError::LengthMismatch {
            expected: 1,
            actual: 2,
        }
    );

    fn assert_std_error<T: std::error::Error>() {}
    assert_std_error::<BackendError>();
}

#[test]
fn memory_info_tracks_live_buffer_bytes() {
    let backend = CpuBackend::default();
    assert_eq!(backend.memory_info(), MemoryInfo { used_bytes: 0 });

    let first = backend.upload(&[1.0, 2.0]).expect("upload must succeed");
    assert_eq!(backend.memory_info().used_bytes, 16);

    {
        let second = backend.alloc::<f64>(3).expect("alloc must succeed");
        assert_eq!(backend.memory_info().used_bytes, 40);
        drop(second);
    }
    assert_eq!(backend.memory_info().used_bytes, 16);

    drop(first);
    assert_eq!(backend.memory_info().used_bytes, 0);
}

#[test]
fn serial_comm_is_single_rank_identity() {
    let comm = SerialComm::new();
    assert_eq!(comm.rank(), 0);
    assert_eq!(comm.size(), 1);
    comm.barrier();
    assert_eq!(comm.all_reduce_sum(3.5), 3.5);
    assert_eq!(SerialComm, comm);
}
