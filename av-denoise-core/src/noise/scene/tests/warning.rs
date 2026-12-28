use std::fmt::Debug;
use std::sync::{Arc, Mutex, Once};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

use crate::noise::scene::state::warn_unreadable_window_once;

const EXPECTED_WARNING: &str = "the scene noise reading found no grain to measure, as on a single \
    frame or a held clip, so it cleans at the lowest strength. This is probably fine";

struct WarningCollector {
    messages: Arc<Mutex<Vec<String>>>,
}

#[derive(Default)]
struct MessageVisitor {
    message: String,
}

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        }
    }
}

impl Subscriber for WarningCollector {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        if *event.metadata().level() != Level::WARN {
            return;
        }

        let mut visitor = MessageVisitor::default();
        event.record(&mut visitor);
        self.messages
            .lock()
            .expect("warning collector lock")
            .push(visitor.message);
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

#[test]
fn unreadable_window_warning_emits_once_without_sigma_guidance() {
    let messages = Arc::new(Mutex::new(Vec::new()));
    let collector = WarningCollector {
        messages: Arc::clone(&messages),
    };

    let warned = Once::new();
    tracing::subscriber::with_default(collector, || {
        warn_unreadable_window_once(&warned);
        warn_unreadable_window_once(&warned);
    });

    let recorded = messages.lock().expect("warning collector lock");
    assert_eq!(recorded.len(), 1, "warning should emit once per process");

    let message = &recorded[0];
    assert_eq!(
        message, EXPECTED_WARNING,
        "unreadable window warning should match expected wording"
    );
    assert!(
        !message.to_ascii_lowercase().contains("sigma"),
        "warning should not mention sigma: {message}"
    );
    assert!(
        message.to_ascii_lowercase().contains("this is probably fine"),
        "warning should reassure the user: {message}"
    );
}
