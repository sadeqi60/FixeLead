import marimo

__generated_with = "0.10.0"
app = marimo.App(width="full", app_title="FixelLead")


@app.cell
def _():
    import marimo as mo
    from fixel_dbs_app import FixelDBSWidget

    widget = mo.ui.anywidget(FixelDBSWidget())
    widget
    return (widget,)


if __name__ == "__main__":
    app.run()
