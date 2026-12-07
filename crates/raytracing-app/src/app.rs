//! FerroUI application bootstrap and lifetime wiring (desktop window + browser single view).

use ferroui_base::media::FontManagerOptions;
use ferroui_base::styling::ThemeVariant;
use ferroui_base::{FerroObjectImpl, Ref, ferro_class, ferro_impl_classes, instantiate};
use ferroui_controls::{
    AppBuilder, Application, ApplicationImpl, ApplicationImplExt, Control, NewApplication, Window,
};
use ferroui_fonts_inter::AppBuilderExtension;
use ferroui_rt_studio_ui::RayTracingStudio;
use ferroui_themes_fluent::FluentTheme;
use std::cell::RefCell;
use std::rc::Rc;

ferroui_markup_xaml::include_compiled_xaml!();
use compiled_markup::THEME_PARTS_FERROUI_THEMES_FLUENT_FLUENTTHEME as THEME_PARTS;

ferroui_base::ferro_thread_local! {
    static STUDIO: RefCell<Option<Rc<RayTracingStudio>>> = const { RefCell::new(None) };
}

#[repr(C)]
pub struct App {
    base: Application,
}

ferro_class!(App: Application);
ferro_impl_classes!(App: FerroObjectImpl);

impl NewApplication for App {
    fn new_application() -> Ref<Self> {
        instantiate(Self {
            base: Application::construct(),
        })
    }
}

impl ApplicationImpl for App {
    fn initialize(this: &Self) {
        this.set_requested_theme_variant(Some(ThemeVariant::dark()));
        this.styles()
            .add(FluentTheme::with_parts(None, THEME_PARTS).as_style());
    }

    fn on_framework_initialization_completed(this: &Self) {
        let studio = RayTracingStudio::new();
        let lifetime = this.application_lifetime();
        if let Some(single) = lifetime
            .as_ref()
            .and_then(|l| l.as_single_view_application_lifetime())
        {
            single.set_main_view(Some(studio.root().upcast::<Control>()));
        } else if let Some(desktop) = lifetime
            .as_ref()
            .and_then(|l| l.as_classic_desktop_style_application_lifetime())
        {
            let window = Window::new();
            window.set_title(Some("FerroUI 3D Studio — ProGPU Ray Tracing".into()));
            window.set_width(1480.0);
            window.set_height(900.0);
            window.set_min_width(960.0);
            window.set_min_height(600.0);
            window.set_content(Some(Control::boxed(studio.root())));
            desktop.set_main_window(Some(window));
        }
        STUDIO.with(|slot| *slot.borrow_mut() = Some(studio));
        Self::parent_on_framework_initialization_completed(this);
    }
}

/// Construct the configured [`AppBuilder`] with embedded Inter font and explicit default family.
pub fn build_app() -> AppBuilder {
    AppBuilder::configure::<App>()
        .with_inter_font()
        .with(Rc::new(FontManagerOptions {
            default_family_name: Some("fonts:Inter#Inter".to_owned()),
            ..Default::default()
        }))
}

/// Access the live studio shell (used by tests and diagnostics).
pub fn with_studio<R>(f: impl FnOnce(&Rc<RayTracingStudio>) -> R) -> Option<R> {
    STUDIO.with(|slot| slot.borrow().as_ref().map(f))
}
