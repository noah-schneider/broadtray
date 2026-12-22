fn main() -> std::io::Result<()> {
    winresource::WindowsResource::new().set_icon("assets/icon.ico").compile()
}
