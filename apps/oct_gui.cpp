// oct_gui: the user-facing OCT control and display application.

#include "oct_main_window.hpp"

#include <QApplication>
#include <QMetaType>

#include <cstdio>

int main(int argc, char** argv) {
    QApplication application(argc, argv);

    // OctSessionStats crosses from the worker thread to the GUI thread through
    // a queued signal, so Qt needs to know how to copy it.
    qRegisterMetaType<oct::OctSessionStats>("oct::OctSessionStats");

    OctMainWindow window;
    window.resize(1280, 800);
    window.show();

    return application.exec();
}
