//! FerroUI application bootstrap and lifetime wiring (desktop window + browser single view)
//! using the custom WinUI 3-based 3D DCC workstation theme (`ferroui-theme-studio`).

use ferroui_base::{FerroObjectImpl, Ref, ferro_class, ferro_impl_classes, instantiate};
use ferroui_controls::{
    AppBuilder, Application, ApplicationImpl, ApplicationImplExt, Control, NewApplication, Window,
};
use ferroui_fonts_inter::AppBuilderExtension;
use ferroui_rt_studio_ui::RayTracingStudio;
use ferroui_theme_studio::{install_studio_workstation_theme, studio_font_manager_options};
use ferroui_themes_winui::WinUITheme;
use std::cell::RefCell;
use std::rc::Rc;

ferroui_markup_xaml::include_compiled_xaml!();
use compiled_markup::THEME_PARTS_FERROUI_THEMES_WINUI_WINUITHEME as THEME_PARTS;

ferroui_base::ferro_thread_local! {
    static STUDIO: RefCell<Option<Rc<RayTracingStudio>>> = const { RefCell::new(None) };
    static INITIAL_OBJ_PATH: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Queue a Wavefront `.obj` file path to load automatically when the desktop Studio launches.
pub fn set_initial_obj_path(path: Option<String>) {
    INITIAL_OBJ_PATH.with(|slot| *slot.borrow_mut() = path);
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
        install_studio_workstation_theme(this, WinUITheme::with_parts(None, THEME_PARTS));
    }

    fn on_framework_initialization_completed(this: &Self) {
        let studio = RayTracingStudio::new();
        let initial_obj = INITIAL_OBJ_PATH.with(|slot| slot.borrow_mut().take());
        if let Some(path) = initial_obj
            && let Ok(scene) =
                ferroui_obj::load_obj_file(&path, ferroui_obj::ObjLoadOptions::default())
        {
            studio.load_obj_scene_into_studio(scene);
        }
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
            window.set_width(1520.0);
            window.set_height(920.0);
            window.set_min_width(1024.0);
            window.set_min_height(640.0);
            window.set_content(Some(Control::boxed(studio.root())));
            desktop.set_main_window(Some(window));
        }
        STUDIO.with(|slot| *slot.borrow_mut() = Some(studio));
        Self::parent_on_framework_initialization_completed(this);
    }
}

/// Construct the configured [`AppBuilder`] with embedded Inter font + Ribbon Symbols font mapping.
pub fn build_app() -> AppBuilder {
    AppBuilder::configure::<App>()
        .with_inter_font()
        .with(Rc::new(studio_font_manager_options()))
}

/// Access the live studio shell (used by tests and diagnostics).
pub fn with_studio<R>(f: impl FnOnce(&Rc<RayTracingStudio>) -> R) -> Option<R> {
    STUDIO.with(|slot| slot.borrow().as_ref().map(f))
}
